"""Print or run repeatable smoke validation commands."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Literal


RunStep = Literal["smoke", "selector", "compare"]


def _load_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("validation manifest must be a JSON object")
    return payload


def _merged_config(manifest: dict[str, Any], *, game_key: str) -> dict[str, Any]:
    games = manifest.get("games")
    if not isinstance(games, dict) or game_key not in games:
        raise KeyError(f"Unknown game key: {game_key}")
    game = games[game_key]
    defaults = manifest.get("defaults", {})
    if not isinstance(game, dict) or not isinstance(defaults, dict):
        raise TypeError("validation manifest has invalid game/default shape")
    global_values = {
        key: value
        for key, value in manifest.items()
        if key not in {"defaults", "games"}
    }
    tool_defaults = {
        "parse_goal": "stats",
        "visible_log_mode": "semantic_fast",
        "quiet_progress": True,
    }
    return {**tool_defaults, **global_values, **defaults, **game}


def _required(config: dict[str, Any], key: str) -> str:
    value = config.get(key)
    if value in {None, ""}:
        raise KeyError(f"validation config missing required key: {key}")
    return str(value)


def _optional_cli(parts: list[str], flag: str, value: Any) -> None:
    if value is not None and value != "":
        parts.extend([flag, str(value)])


def _command_text(parts: list[str]) -> str:
    rendered: list[str] = []
    for part in parts:
        text = str(part)
        if any(character.isspace() for character in text):
            rendered.append(f'"{text}"')
        else:
            rendered.append(text)
    return " ".join(rendered)


def _selector_enabled(config: dict[str, Any]) -> bool:
    return bool(config.get("selector_attribution", False))


def build_command_args(manifest: dict[str, Any], *, game_key: str) -> tuple[list[str], list[str]]:
    config = _merged_config(manifest, game_key=game_key)
    smoke_parts, _, compare_parts = build_pipeline_command_args(config, game_key=game_key)
    return smoke_parts, compare_parts


def build_pipeline_command_args(
    config: dict[str, Any],
    *,
    game_key: str,
) -> tuple[list[str], list[str] | None, list[str]]:
    output_dir = _required(config, "output_dir")
    analysis_json = str(config.get("analysis_json") or f"{output_dir}\\analysis.json")
    selector_output_dir = str(config.get("selector_output_dir") or f"{output_dir}\\selector_attribution")
    selector_analysis_json = str(
        config.get("selector_analysis_json") or f"{selector_output_dir}\\analysis-with-selectors.json"
    )
    parsed_json_for_compare = selector_analysis_json if _selector_enabled(config) else analysis_json
    checkpoint_json = str(config.get("checkpoint_json") or f"{output_dir}\\checkpoint.json")
    truth_report_md = str(config.get("truth_report_md") or f"{output_dir}\\truth-report.md")
    truth_report_json = str(config.get("truth_report_json") or f"{output_dir}\\truth-report.json")

    smoke_parts = [
        sys.executable,
        "-m",
        "app.cli.smoke",
        "--vod-url",
        _required(config, "vod_url"),
        "--start",
        _required(config, "start"),
        "--duration",
        _required(config, "duration"),
        "--chunk-duration",
        _required(config, "chunk_duration"),
        "--idle-fps",
        _required(config, "idle_fps"),
        "--active-fps",
        _required(config, "active_fps"),
        "--ocr-backend",
        _required(config, "ocr_backend"),
        "--ocr-device",
        _required(config, "ocr_device"),
        "--roi-config",
        _required(config, "roi_config"),
        "--snapshot-dir",
        output_dir,
        "--output-json",
        analysis_json,
        "--checkpoint-json",
        checkpoint_json,
        "--checkpoint-interval",
        _required(config, "checkpoint_interval"),
        "--seed-analysis-json",
        _required(config, "seed_json"),
        "--debug-mode",
        _required(config, "debug_mode"),
        "--parse-goal",
        _required(config, "parse_goal"),
        "--visible-log-mode",
        _required(config, "visible_log_mode"),
        "--vod-id",
        str(config.get("vod_id") or "smoke"),
        "--game-index",
        str(config.get("game_index") or 0),
    ]
    _optional_cli(smoke_parts, "--stream-quality", config.get("stream_quality"))
    _optional_cli(smoke_parts, "--ffmpeg-path", config.get("ffmpeg_path"))
    _optional_cli(smoke_parts, "--process-timeout", config.get("process_timeout"))
    _optional_cli(smoke_parts, "--vod-cache-dir", config.get("vod_cache_dir"))
    _optional_cli(smoke_parts, "--cache-policy", config.get("cache_policy"))
    _optional_cli(smoke_parts, "--cache-max-age", config.get("cache_max_age"))
    _optional_cli(smoke_parts, "--cache-max-bytes", config.get("cache_max_bytes"))
    if bool(config.get("seed_history_from_analysis", False)):
        smoke_parts.append("--seed-history-from-analysis")
    if bool(config.get("quiet_progress", True)):
        smoke_parts.append("--quiet-progress")

    selector_parts: list[str] | None = None
    if _selector_enabled(config):
        selector_parts = [
            sys.executable,
            "-m",
            "app.parsers.selectors.attribution",
            "--analysis-json",
            analysis_json,
            "--roi-config",
            _required(config, "roi_config"),
            "--output-dir",
            selector_output_dir,
            "--ffmpeg-path",
            str(config.get("ffmpeg_path") or "ffmpeg"),
            "--process-timeout",
            str(config.get("process_timeout") or 900),
            "--ocr-backend",
            _required(config, "ocr_backend"),
            "--ocr-device",
            _required(config, "ocr_device"),
            "--window-sec",
            str(config.get("selector_window_sec") or 1.5),
            "--fps",
            str(config.get("selector_fps") or 4.0),
        ]

    compare_parts = [
        sys.executable,
        "-m",
        "app.tools.reference_truth_compare",
        "--truth-json",
        _required(config, "truth_json"),
        "--parsed-json",
        parsed_json_for_compare,
        "--game-key",
        game_key,
        "--output-md",
        truth_report_md,
        "--output-json",
        truth_report_json,
    ]
    return smoke_parts, selector_parts, compare_parts


def build_commands(manifest: dict[str, Any], *, game_key: str) -> tuple[str, str]:
    smoke_parts, compare_parts = build_command_args(manifest, game_key=game_key)
    smoke_prefix = "$env:FFMPEG_HWACCEL='off'; "
    return smoke_prefix + _command_text(smoke_parts), _command_text(compare_parts)


def build_pipeline_commands(manifest: dict[str, Any], *, game_key: str) -> tuple[str, str | None, str]:
    config = _merged_config(manifest, game_key=game_key)
    smoke_parts, selector_parts, compare_parts = build_pipeline_command_args(config, game_key=game_key)
    smoke_prefix = "$env:FFMPEG_HWACCEL='off'; "
    return (
        smoke_prefix + _command_text(smoke_parts),
        None if selector_parts is None else _command_text(selector_parts),
        _command_text(compare_parts),
    )


def _game_keys(manifest: dict[str, Any], requested: str) -> list[str]:
    games = manifest.get("games")
    if not isinstance(games, dict):
        raise TypeError("validation manifest must contain a games object")
    if requested == "all":
        return list(games)
    if requested not in games:
        raise KeyError(f"Unknown game key: {requested}")
    return [requested]


def _run_command(parts: list[str], *, env: dict[str, str], cwd: Path) -> None:
    subprocess.run(parts, cwd=str(cwd), env=env, check=True)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="config/validation_runs.json")
    parser.add_argument("--game-key", required=True, help="Game key from manifest, or 'all'.")
    parser.add_argument(
        "--run",
        action="store_true",
        help="Execute the smoke and compare commands. Default is print-only.",
    )
    parser.add_argument(
        "--step",
        choices=("all", "smoke", "selector", "compare"),
        default="all",
        help="Which validation step to print or run.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    manifest_path = Path(args.manifest)
    manifest = _load_manifest(manifest_path)
    root = manifest_path.resolve().parent.parent
    env = dict(os.environ, FFMPEG_HWACCEL="off")

    for game_key in _game_keys(manifest, args.game_key):
        config = _merged_config(manifest, game_key=game_key)
        smoke_args, selector_args, compare_args = build_pipeline_command_args(config, game_key=game_key)
        smoke_command, selector_command, compare_command = build_pipeline_commands(manifest, game_key=game_key)
        print(f"# {game_key}")
        if args.step in {"all", "smoke"}:
            print("# Smoke")
            print(smoke_command)
            if args.run:
                _run_command(smoke_args, env=env, cwd=root)
        if args.step in {"all", "selector"} and selector_args is not None and selector_command is not None:
            print("# Selector")
            print(selector_command)
            if args.run:
                _run_command(selector_args, env=env, cwd=root)
        if args.step in {"all", "compare"}:
            print("# Compare")
            print(compare_command)
            if args.run:
                _run_command(compare_args, env=env, cwd=root)
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
