"""Smoke-parse one bounded Codenames game window from a VOD"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

from app.core.models import CardColor, PlayerRole, PlayerRosterEntry, TeamColor
from app.core.settings import get_settings
from app.parsers.banner import (
    _build_banner_clue_event,
    _infer_active_guessing_team,
    _last_clue_event,
    _opposite_team,
    _parse_center_clue_banner,
    _parse_center_clue_count_bubble,
    _refine_visible_events_from_banner,
)
from app.parsers.gamelog import ClueEvent, GuessEvent
from app.infra.roi_config import load_roi_config
from app.runtime.smoke.board_reveals import (
    _capture_board_reveal_baseline,
    _cell_color_statistics,
    _detect_board_reveal_guess_events,
    _detect_revealed_card_color,
    _sample_board_cell_surface,
    detect_hsv,
)
from app.runtime.smoke.cycle.runner import smoke_parse_game_cycle
from app.runtime.smoke.observations import (
    _avatar_hash_distance,
    _board_cell_quality,
    _board_is_usable,
    _board_quality,
    _board_signature,
    _find_matching_roster_identity,
    _materialize_board_observations,
    _materialize_roster_observations,
    _merge_board_states,
    _merge_rosters,
    _observe_board_state,
    _observe_roster,
    _player_name_quality,
    _roster_identity,
    _roster_is_usable,
    _roster_quality,
    _roster_signature,
    _should_replace_roster_name,
)
from app.runtime.smoke.runtime_models import SmokeChangeEvent, SmokeParseResult
from app.vision.ocr.backends import create_ocr_backend_with_preflight
from app.vision.ocr.preprocessing import collapse_whitespace
from app.infra.vod_source import VodSource


def parse_time_offset(value: str) -> float:
    """Parse either raw seconds or `HH:MM:SS` timestamps."""

    stripped = value.strip()
    if ":" not in stripped:
        return float(stripped)

    parts = stripped.split(":")
    if len(parts) != 3:
        raise ValueError("Timestamp must be raw seconds or HH:MM:SS")
    hours, minutes, seconds = parts
    return (int(hours) * 3600) + (int(minutes) * 60) + float(seconds)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the smoke module CLI parser."""

    settings = get_settings()
    parser = argparse.ArgumentParser(description="Smoke-parse one Codenames game cycle from a VOD.")
    parser.add_argument("--vod-url", required=True)
    parser.add_argument("--start", required=True, help="Raw seconds or HH:MM:SS")
    parser.add_argument("--duration", type=float, default=900.0)
    parser.add_argument("--chunk-duration", type=float, default=120.0)
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Optional fixed fps override. Omit to use adaptive idle/active sampling.",
    )
    parser.add_argument("--idle-fps", type=float, default=1.0)
    parser.add_argument("--active-fps", type=float, default=2.0)
    parser.add_argument("--active-window", type=float, default=12.0)
    parser.add_argument("--roi-config", default="config/rois.example.json")
    parser.add_argument("--ocr-backend", choices=("paddle", "easyocr"), default="easyocr")
    parser.add_argument("--ocr-device", default=None, help="OCR device, e.g. cpu or gpu:0")
    parser.add_argument("--snapshot-dir", default="debug_snapshots/smoke")
    parser.add_argument("--vod-id", default="smoke")
    parser.add_argument("--game-index", type=int, default=0)
    parser.add_argument("--stream-quality", default="best")
    parser.add_argument("--ffmpeg-path", default=settings.ffmpeg_path)
    parser.add_argument("--process-timeout", type=float, default=180.0)
    parser.add_argument("--quiet-progress", action="store_true")
    parser.add_argument("--output-json", default=None, help="Optional path to write the final smoke result JSON.")
    parser.add_argument(
        "--seed-analysis-json",
        default=None,
        help="Optional existing analysis JSON to seed roster and board words for stitched acceptance runs.",
    )
    return parser


def _load_seeded_runtime_inputs(
    analysis_json_path: str | None,
) -> tuple[list[PlayerRosterEntry] | None, list[str] | None, list[ClueEvent | GuessEvent] | None]:
    if not analysis_json_path:
        return None, None, None

    payload = json.loads(Path(analysis_json_path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("seed analysis json must contain an object")

    seeded_roster: list[PlayerRosterEntry] = []
    roster_payload = payload.get("roster", [])
    if not isinstance(roster_payload, list):
        raise TypeError("seed analysis roster must be a list")
    for item in roster_payload:
        if not isinstance(item, dict):
            continue
        seeded_roster.append(
            PlayerRosterEntry(
                player_name=collapse_whitespace(
                    str(item.get("player_name") or item.get("display_name") or "")
                ).casefold(),
                display_name=str(item["display_name"]),
                team_color=TeamColor(str(item["team_color"])),
                role=PlayerRole(str(item["role"])),
                avatar_hash=item.get("avatar_hash"),
            )
        )

    board_words_payload = payload.get("board_words", [])
    if not isinstance(board_words_payload, list):
        raise TypeError("seed analysis board_words must be a list")
    seeded_board_words = [str(word).strip().upper() for word in board_words_payload]
    if seeded_board_words and len(seeded_board_words) != 25:
        raise ValueError("seed analysis board_words must contain exactly 25 items")

    seeded_history: list[ClueEvent | GuessEvent] = []
    turns_payload = payload.get("turns", [])
    if turns_payload is not None and not isinstance(turns_payload, list):
        raise TypeError("seed analysis turns must be a list when present")
    for turn_index, turn in enumerate(turns_payload or []):
        if not isinstance(turn, dict):
            continue
        timestamp_sec = float(turn.get("timestamp_sec") or 0.0)
        team_color = TeamColor(str(turn["team_color"]))
        clue_event = ClueEvent(
            team_color=team_color,
            spymaster_name=str(turn["spymaster_name"]),
            clue_text=str(turn["clue_text"]).strip().upper(),
            clue_count=str(turn["clue_count"]),
            timestamp_sec=timestamp_sec,
            sequence_index=turn_index * 100,
            confidence=float(turn.get("confidence") or 1.0),
        )
        seeded_history.append(clue_event)
        guesses_payload = turn.get("guesses", [])
        if guesses_payload is not None and not isinstance(guesses_payload, list):
            raise TypeError("seed analysis turn guesses must be a list when present")
        for guess_index, guess in enumerate(guesses_payload or [], start=1):
            if not isinstance(guess, dict):
                continue
            seeded_history.append(
                GuessEvent(
                    player_name=str(guess.get("player_name") or "unknown"),
                    word=str(guess["word"]).strip().upper(),
                    card_color=CardColor(str(guess["card_color"])),
                    timestamp_sec=float(guess.get("timestamp_sec") or timestamp_sec),
                    sequence_index=(turn_index * 100) + guess_index,
                    confidence=float(guess.get("confidence") or 1.0),
                )
            )

    seeded_history.sort(key=lambda event: (event.timestamp_sec, event.sequence_index))
    return seeded_roster or None, seeded_board_words or None, seeded_history or None


def main(argv: list[str] | None = None) -> int:
    """Run the smoke parser as a module command."""

    wall_clock_start = perf_counter()
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    roi_config = load_roi_config(args.roi_config)
    seeded_roster, seeded_board_words, seeded_history = _load_seeded_runtime_inputs(args.seed_analysis_json)
    backend_kwargs: dict[str, object] = {}
    if args.ocr_backend == "paddle" and args.ocr_device is not None:
        backend_kwargs["device"] = args.ocr_device
    if args.ocr_backend == "easyocr" and args.ocr_device is not None:
        normalized_device = str(args.ocr_device).lower()
        backend_kwargs["gpu"] = normalized_device.startswith("gpu")
    ocr_backend = create_ocr_backend_with_preflight(args.ocr_backend, **backend_kwargs)
    progress_callback = None if args.quiet_progress else lambda message: print(message, file=sys.stderr)
    vod_source = VodSource(
        ffmpeg_path=args.ffmpeg_path,
        stream_quality=args.stream_quality,
        process_timeout_sec=args.process_timeout,
    )
    result = smoke_parse_game_cycle(
        vod_source=vod_source,
        vod_url=args.vod_url,
        start_sec=parse_time_offset(args.start),
        duration_sec=args.duration,
        fps=args.fps,
        chunk_duration_sec=args.chunk_duration,
        idle_fps=args.idle_fps,
        active_fps=args.active_fps,
        active_window_sec=args.active_window,
        roi_config=roi_config,
        ocr_backend=ocr_backend,
        vod_id=args.vod_id,
        game_index=args.game_index,
        snapshot_dir=args.snapshot_dir,
        progress_callback=progress_callback,
        seeded_roster=seeded_roster,
        seeded_board_words=seeded_board_words,
        seeded_history=seeded_history,
    )
    result = result.model_copy(update={"wall_clock_sec": round(perf_counter() - wall_clock_start, 3)})
    result_json = json.dumps(result.model_dump(mode="json"), indent=2)
    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(result_json, encoding="utf-8")
    print(result_json)
    return 0


__all__ = [
    "SmokeChangeEvent",
    "SmokeParseResult",
    "build_arg_parser",
    "detect_hsv",
    "main",
    "parse_time_offset",
    "smoke_parse_game_cycle",
    "_avatar_hash_distance",
    "_board_cell_quality",
    "_board_is_usable",
    "_board_quality",
    "_board_signature",
    "_build_banner_clue_event",
    "_capture_board_reveal_baseline",
    "_cell_color_statistics",
    "_detect_board_reveal_guess_events",
    "_detect_revealed_card_color",
    "_find_matching_roster_identity",
    "_infer_active_guessing_team",
    "_last_clue_event",
    "_materialize_board_observations",
    "_materialize_roster_observations",
    "_merge_board_states",
    "_merge_rosters",
    "_observe_board_state",
    "_observe_roster",
    "_opposite_team",
    "_parse_center_clue_banner",
    "_parse_center_clue_count_bubble",
    "_player_name_quality",
    "_refine_visible_events_from_banner",
    "_roster_identity",
    "_roster_is_usable",
    "_roster_quality",
    "_roster_signature",
    "_sample_board_cell_surface",
    "_should_replace_roster_name",
]


if __name__ == "__main__":
    raise SystemExit(main())
