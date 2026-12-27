"""Probe endgame reveal recovery from saved PNG frames only."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

from app.core.models import BoardCell, BoardState, ImageBoundingBox, TeamColor
from app.infra.roi_config import crop_roi, load_roi_config
from app.parsers.board import estimate_board_cell_boxes
from app.parsers.gamelog import GuessEvent
from app.runtime.smoke.board_reveal_stats import (
    capture_board_reveal_baseline,
    cell_color_statistics,
    detect_revealed_card_color,
    sample_board_cell_surface,
    score_board_reveal_candidate,
)
from app.runtime.smoke.final_recovery_selector import (
    finalize_final_recovery_votes,
    record_final_recovery_vote,
    summarize_final_recovery_vote_state,
)

FRAME_NAME_PATTERN = re.compile(r"^frame-(\d+\.\d{3})\.png$")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-json", required=True)
    parser.add_argument("--roi-config", required=True)
    parser.add_argument("--frames-dir", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--baseline-time", type=float, required=True)
    parser.add_argument("--scan-start", type=float, required=True)
    parser.add_argument("--scan-stop", type=float, required=True)
    parser.add_argument("--turn-index", type=int, default=None)
    return parser.parse_args()


def _load_analysis(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("analysis-json must contain an object")
    return payload


def _load_board_words(analysis: dict[str, object]) -> list[str]:
    board_words = [str(word).strip().upper() for word in analysis.get("board_words", [])]
    if len(board_words) != 25:
        raise ValueError("analysis must contain exactly 25 board words")
    return board_words


def _load_turns(analysis: dict[str, object]) -> list[dict[str, object]]:
    game_record = analysis.get("game_record")
    if not isinstance(game_record, dict):
        raise ValueError("analysis is missing game_record")
    turns = game_record.get("turns")
    if not isinstance(turns, list) or not turns:
        raise ValueError("analysis game_record must contain at least one turn")
    parsed_turns: list[dict[str, object]] = []
    for turn in turns:
        if isinstance(turn, dict):
            parsed_turns.append(turn)
    if not parsed_turns:
        raise ValueError("analysis turns list does not contain any objects")
    return parsed_turns


def _resolve_target_turn(
    turns: list[dict[str, object]],
    turn_index: int | None,
) -> tuple[int, dict[str, object]]:
    if turn_index is None:
        return len(turns) - 1, turns[-1]
    if turn_index < 0 or turn_index >= len(turns):
        raise IndexError(f"turn-index {turn_index} is out of bounds for {len(turns)} turns")
    return turn_index, turns[turn_index]


def _parse_selection_target(clue_count: str) -> int | None:
    normalized = str(clue_count or "").strip().casefold()
    if normalized.isdigit():
        return int(normalized)
    if normalized == "infinity":
        return None
    return None


def _materialize_board_state(
    frame: np.ndarray,
    board_words: list[str],
    roi_config,
) -> BoardState:
    board_frame = crop_roi(frame, roi_config.require("board_region"))
    boxes = estimate_board_cell_boxes(board_frame)
    return BoardState(
        cells=[
            BoardCell(
                row=index // 5,
                col=index % 5,
                word=board_words[index],
                confidence=1.0,
                box=box if isinstance(box, ImageBoundingBox) else ImageBoundingBox.model_validate(box),
            )
            for index, box in enumerate(boxes)
        ]
    )


def _list_saved_frames(frames_dir: Path) -> dict[float, Path]:
    frame_paths: dict[float, Path] = {}
    for path in sorted(frames_dir.glob("frame-*.png")):
        match = FRAME_NAME_PATTERN.match(path.name)
        if match is None:
            continue
        timestamp_sec = round(float(match.group(1)), 3)
        frame_paths[timestamp_sec] = path
    if not frame_paths:
        raise ValueError(f"no saved frame PNGs found under {frames_dir}")
    return frame_paths


def _require_frame(frame_paths: dict[float, Path], timestamp_sec: float) -> Path:
    rounded_timestamp = round(timestamp_sec, 3)
    try:
        return frame_paths[rounded_timestamp]
    except KeyError as exc:
        raise FileNotFoundError(f"missing saved frame for {rounded_timestamp:.3f}s") from exc


def _select_scan_frames(
    frame_paths: dict[float, Path],
    *,
    scan_start_sec: float,
    scan_stop_sec: float,
) -> list[tuple[float, Path]]:
    if scan_stop_sec < scan_start_sec:
        raise ValueError("scan-stop must be >= scan-start")
    selected = [
        (timestamp_sec, path)
        for timestamp_sec, path in sorted(frame_paths.items())
        if scan_start_sec <= timestamp_sec <= scan_stop_sec
    ]
    if not selected:
        raise ValueError(
            f"no saved frames found between {scan_start_sec:.3f}s and {scan_stop_sec:.3f}s"
        )
    return selected


def _load_image_bgr(path: Path) -> np.ndarray:
    rgb = Image.open(path).convert("RGB")
    return np.asarray(rgb)[:, :, ::-1].copy()


def _normalize_word_set(turns: list[dict[str, object]]) -> set[str]:
    words: set[str] = set()
    for turn in turns:
        guesses = turn.get("guesses", [])
        if not isinstance(guesses, list):
            continue
        for guess in guesses:
            if not isinstance(guess, dict):
                continue
            word = str(guess.get("word") or "").strip().upper()
            if word:
                words.add(word)
    return words


def _guess_summary(guess: dict[str, object]) -> dict[str, object]:
    return {
        "word": str(guess.get("word") or "").strip().upper(),
        "card_color": str(guess.get("card_color") or "").strip().casefold() or None,
        "timestamp_sec": float(guess.get("timestamp_sec") or 0.0),
        "confidence": float(guess.get("confidence") or 0.0),
        "player_name": str(guess.get("player_name") or "").strip() or None,
        "result": str(guess.get("result") or "").strip().casefold() or None,
    }


def run_probe(
    *,
    analysis_json_path: Path,
    roi_config_path: Path,
    frames_dir: Path,
    output_json_path: Path,
    baseline_time_sec: float,
    scan_start_sec: float,
    scan_stop_sec: float,
    turn_index: int | None,
) -> dict[str, object]:
    analysis = _load_analysis(analysis_json_path)
    board_words = _load_board_words(analysis)
    turns = _load_turns(analysis)
    resolved_turn_index, target_turn = _resolve_target_turn(turns, turn_index)
    roi_config = load_roi_config(roi_config_path)

    frame_paths = _list_saved_frames(frames_dir)
    baseline_path = _require_frame(frame_paths, baseline_time_sec)
    scan_frames = _select_scan_frames(
        frame_paths,
        scan_start_sec=scan_start_sec,
        scan_stop_sec=scan_stop_sec,
    )

    baseline_frame = _load_image_bgr(baseline_path)
    board_state = _materialize_board_state(baseline_frame, board_words, roi_config)
    board_baseline = capture_board_reveal_baseline(baseline_frame, roi_config, board_state)

    guessed_before_target = _normalize_word_set(turns[:resolved_turn_index])
    target_turn_guesses = target_turn.get("guesses", [])
    if not isinstance(target_turn_guesses, list):
        raise TypeError("target turn guesses must be a list")
    existing_target_guesses = [
        _guess_summary(guess)
        for guess in target_turn_guesses
        if isinstance(guess, dict) and str(guess.get("word") or "").strip()
    ]
    existing_target_words = {
        str(guess["word"]).strip().upper()
        for guess in existing_target_guesses
        if guess["word"]
    }
    unresolved_cells = [
        cell
        for cell in board_state.cells
        if cell.word not in guessed_before_target and cell.word not in existing_target_words
    ]
    if not unresolved_cells:
        raise ValueError("no unresolved board words remain for the selected turn")

    preferred_team_color = None
    normalized_team_color = str(target_turn.get("team_color") or "").strip().casefold()
    if normalized_team_color in {TeamColor.BLUE.value, TeamColor.RED.value}:
        preferred_team_color = TeamColor(normalized_team_color)
    target_count = _parse_selection_target(str(target_turn.get("clue_count") or ""))
    selection_count = (
        len(unresolved_cells)
        if target_count is None
        else max(0, target_count - len(existing_target_guesses))
    )

    vote_state: dict[tuple[int, int], dict[str, object]] = {}
    frame_results: list[dict[str, object]] = []
    for timestamp_sec, frame_path in scan_frames:
        frame = _load_image_bgr(frame_path)
        board_frame = crop_roi(frame, roi_config.require("board_region"))
        frame_candidates: list[dict[str, object]] = []

        for cell in unresolved_cells:
            key = (cell.row, cell.col)
            baseline_stats = board_baseline.get(key)
            if baseline_stats is None:
                continue

            sample = sample_board_cell_surface(board_frame, cell.box)
            detected_color = detect_revealed_card_color(sample, baseline_stats)
            if detected_color is None:
                continue

            mean_bgr, mean_hsv = cell_color_statistics(sample)
            baseline_bgr, baseline_hsv = baseline_stats
            delta_bgr = float(np.linalg.norm(mean_bgr - baseline_bgr))
            delta_hsv = float(np.linalg.norm(mean_hsv - baseline_hsv))
            confidence = score_board_reveal_candidate(sample, baseline_stats, detected_color)
            event = GuessEvent(
                player_name="unknown",
                word=cell.word,
                card_color=detected_color,
                timestamp_sec=timestamp_sec,
                sequence_index=(cell.row * 5) + cell.col,
                confidence=confidence,
            )
            record_final_recovery_vote(
                vote_state,
                key=key,
                event=event,
                source="board",
            )

            frame_candidates.append(
                {
                    "word": cell.word,
                    "row": cell.row,
                    "col": cell.col,
                    "card_color": detected_color.value,
                    "confidence": round(confidence, 4),
                    "delta_bgr": round(delta_bgr, 4),
                    "delta_hsv": round(delta_hsv, 4),
                    "mean_bgr": [round(float(value), 2) for value in mean_bgr.tolist()],
                    "mean_hsv": [round(float(value), 2) for value in mean_hsv.tolist()],
                    "team_match": detected_color.value == normalized_team_color,
                }
            )

        frame_results.append(
            {
                "timestamp_sec": round(timestamp_sec, 3),
                "frame_path": str(frame_path),
                "candidate_count": len(frame_candidates),
                "candidates": sorted(
                    frame_candidates,
                    key=lambda item: (item["confidence"], item["word"]),
                    reverse=True,
                ),
            }
        )

    summarized_by_key = {
        tuple(candidate["key"]): {
            key: value
            for key, value in candidate.items()
            if key != "selected_event"
        }
        for candidate in summarize_final_recovery_vote_state(
            vote_state,
            preferred_team_color=preferred_team_color,
        )
    }
    ranked_vote_summary: list[dict[str, object]] = []
    for cell in unresolved_cells:
        key = (cell.row, cell.col)
        candidate = summarized_by_key.get(key)
        if candidate is None:
            ranked_vote_summary.append(
                {
                    "key": [cell.row, cell.col],
                    "word": cell.word,
                    "row": cell.row,
                    "col": cell.col,
                    "selected_color": None,
                    "selected_weight": 0.0,
                    "selected_count": 0,
                    "selected_confidence": 0.0,
                    "selected_timestamp": None,
                    "rank_score": 0.0,
                    "timestamps_seen": [],
                    "first_seen_timestamp_sec": None,
                    "latest_timestamp_sec": None,
                    "preferred_total_weight": 0.0,
                    "preferred_total_count": 0,
                    "preferred_best_confidence": 0.0,
                    "preferred_latest_timestamp": None,
                    "late_preferred_weight": 0.0,
                    "late_preferred_count": 0,
                    "late_preferred_best_confidence": 0.0,
                    "late_preferred_latest_timestamp": None,
                    "late_neutral_weight": 0.0,
                    "late_neutral_count": 0,
                    "late_neutral_best_confidence": 0.0,
                    "late_neutral_latest_timestamp": None,
                    "late_flip_to_preferred_team": False,
                    "source_counts": {},
                    "color_weights": {},
                    "color_counts": {},
                    "timestamps_by_color": {},
                    "best_confidences_by_color": {},
                    "latest_timestamps_by_color": {},
                }
            )
            continue
        ranked_vote_summary.append(
            {
                **candidate,
                "key": [cell.row, cell.col],
                "row": cell.row,
                "col": cell.col,
            }
        )
    ranked_vote_summary.sort(
        key=lambda item: (
            float(item.get("rank_score") or 0.0),
            int(item.get("late_preferred_count") or 0),
            float(item.get("selected_weight") or 0.0),
            str(item.get("word") or ""),
        ),
        reverse=True,
    )

    finalized_events = finalize_final_recovery_votes(
        vote_state,
        target_count=selection_count,
        preferred_team_color=preferred_team_color,
    )
    ranked_selected_candidates = [
        {
            "word": event.word,
            "card_color": event.card_color.value,
            "timestamp_sec": event.timestamp_sec,
            "confidence": event.confidence,
            "rank_score": next(
                (
                    float(item.get("rank_score") or 0.0)
                    for item in ranked_vote_summary
                    if item.get("word") == event.word
                ),
                0.0,
            ),
            "row": event.sequence_index // 5,
            "col": event.sequence_index % 5,
        }
        for event in finalized_events
    ]
    selected_recovery_guesses = [
        {
            "word": item["word"],
            "card_color": item["card_color"],
            "timestamp_sec": item["timestamp_sec"],
            "confidence": item["confidence"],
            "rank_score": item["rank_score"],
        }
        for item in sorted(
            ranked_selected_candidates,
            key=lambda item: (float(item["timestamp_sec"] or 0.0), int(item["row"]), int(item["col"])),
        )
    ]

    projected_final_turn_guesses = [
        *existing_target_guesses,
        *selected_recovery_guesses,
    ]

    output = {
        "analysis_json": str(analysis_json_path),
        "roi_config": str(roi_config_path),
        "frames_dir": str(frames_dir),
        "baseline_frame": {
            "timestamp_sec": round(baseline_time_sec, 3),
            "path": str(baseline_path),
        },
        "scan_window": {
            "start_sec": round(scan_start_sec, 3),
            "stop_sec": round(scan_stop_sec, 3),
            "frame_count": len(scan_frames),
        },
        "target_turn": {
            "turn_index": resolved_turn_index,
            "team_color": str(target_turn.get("team_color") or "").strip().casefold(),
            "clue_text": str(target_turn.get("clue_text") or "").strip(),
            "clue_count": str(target_turn.get("clue_count") or "").strip(),
            "timestamp_sec": float(target_turn.get("timestamp_sec") or 0.0),
        },
        "preferred_card_color": normalized_team_color or None,
        "target_count": target_count,
        "selection_count": selection_count,
        "guessed_before_target_turn": sorted(guessed_before_target),
        "existing_target_guesses": existing_target_guesses,
        "unresolved_words": [
            {
                "word": cell.word,
                "row": cell.row,
                "col": cell.col,
            }
            for cell in unresolved_cells
        ],
        "frame_results": frame_results,
        "vote_summary": ranked_vote_summary,
        "selected_recovery_guesses": selected_recovery_guesses,
        "projected_final_turn_guesses": projected_final_turn_guesses,
    }

    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    return output


def main() -> int:
    args = _parse_args()
    result = run_probe(
        analysis_json_path=Path(args.analysis_json),
        roi_config_path=Path(args.roi_config),
        frames_dir=Path(args.frames_dir),
        output_json_path=Path(args.output_json),
        baseline_time_sec=args.baseline_time,
        scan_start_sec=args.scan_start,
        scan_stop_sec=args.scan_stop,
        turn_index=args.turn_index,
    )
    print(
        json.dumps(
            {
                "output_json": str(Path(args.output_json)),
                "selection_count": result["selection_count"],
                "selected_recovery_guesses": [
                    f"{guess['word']}:{guess['card_color']}"
                    for guess in result["selected_recovery_guesses"]
                ],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
