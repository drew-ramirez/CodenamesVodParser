"""Run raw track-record smoke parses and aggregate player winrates."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


DEFAULT_OUTPUT_DIR = "build/validation/track-record"


def _load_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("validation manifest must be a JSON object")
    return payload


def _game_keys(manifest: dict[str, Any], requested: str) -> list[str]:
    games = manifest.get("games")
    if not isinstance(games, dict):
        raise TypeError("validation manifest must contain a games object")
    if requested == "all":
        return list(games)
    if requested not in games:
        raise KeyError(f"Unknown game key: {requested}")
    return [requested]


def _merged_config(manifest: dict[str, Any], *, game_key: str) -> dict[str, Any]:
    games = manifest.get("games")
    if not isinstance(games, dict) or game_key not in games:
        raise KeyError(f"Unknown game key: {game_key}")
    defaults = manifest.get("defaults", {})
    game = games[game_key]
    if not isinstance(defaults, dict) or not isinstance(game, dict):
        raise TypeError("validation manifest has invalid game/default shape")
    global_values = {
        key: value
        for key, value in manifest.items()
        if key not in {"defaults", "games"}
    }
    tool_defaults = {
        "checkpoint_interval": 30,
        "debug_mode": "lean",
        "visible_log_mode": "semantic_fast",
        "quiet_progress": True,
    }
    return {**tool_defaults, **global_values, **defaults, **game, "parse_goal": "track_record"}


def _required(config: dict[str, Any], key: str) -> str:
    value = config.get(key)
    if value in {None, ""}:
        raise KeyError(f"track-record config missing required key: {key}")
    return str(value)


def _optional_cli(parts: list[str], flag: str, value: Any) -> None:
    if value is not None and value != "":
        parts.extend([flag, str(value)])


def _command_text(parts: list[str]) -> str:
    rendered: list[str] = []
    for part in parts:
        text = str(part)
        rendered.append(f'"{text}"' if any(character.isspace() for character in text) else text)
    return " ".join(rendered)


def _game_output_dir(output_dir: str | Path, game_key: str) -> Path:
    return Path(output_dir) / game_key


def build_command_args(
    manifest: dict[str, Any],
    *,
    game_key: str,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    use_seed_roster: bool = True,
) -> list[str]:
    """Build the smoke command without truth, history, board, or selector attribution."""

    config = _merged_config(manifest, game_key=game_key)
    game_dir = _game_output_dir(output_dir, game_key)
    analysis_json = str(game_dir / "analysis.json")
    checkpoint_json = str(game_dir / "checkpoint.json")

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
        "--roi-config",
        _required(config, "roi_config"),
        "--snapshot-dir",
        str(game_dir),
        "--output-json",
        analysis_json,
        "--checkpoint-json",
        checkpoint_json,
        "--checkpoint-interval",
        _required(config, "checkpoint_interval"),
        "--debug-mode",
        _required(config, "debug_mode"),
        "--parse-goal",
        "track_record",
        "--visible-log-mode",
        _required(config, "visible_log_mode"),
        "--vod-id",
        str(config.get("vod_id") or "smoke"),
        "--game-index",
        str(config.get("game_index") or 0),
    ]
    _optional_cli(smoke_parts, "--ocr-device", config.get("ocr_device"))
    _optional_cli(smoke_parts, "--fps", config.get("fps"))
    _optional_cli(smoke_parts, "--active-window", config.get("active_window"))
    if use_seed_roster and config.get("seed_json"):
        _optional_cli(smoke_parts, "--seed-analysis-json", config.get("seed_json"))
        smoke_parts.append("--seed-roster-only")
    _optional_cli(smoke_parts, "--stream-quality", config.get("stream_quality"))
    _optional_cli(smoke_parts, "--ffmpeg-path", config.get("ffmpeg_path"))
    _optional_cli(smoke_parts, "--process-timeout", config.get("process_timeout"))
    _optional_cli(smoke_parts, "--vod-cache-dir", config.get("vod_cache_dir"))
    _optional_cli(smoke_parts, "--cache-policy", config.get("cache_policy"))
    _optional_cli(smoke_parts, "--cache-max-age", config.get("cache_max_age"))
    _optional_cli(smoke_parts, "--cache-max-bytes", config.get("cache_max_bytes"))
    if bool(config.get("quiet_progress", True)):
        smoke_parts.append("--quiet-progress")
    return smoke_parts


def build_command(
    manifest: dict[str, Any],
    *,
    game_key: str,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    use_seed_roster: bool = True,
) -> str:
    return "$env:FFMPEG_HWACCEL='off'; " + _command_text(
        build_command_args(
            manifest,
            game_key=game_key,
            output_dir=output_dir,
            use_seed_roster=use_seed_roster,
        )
    )


def build_commands(
    manifest: dict[str, Any],
    *,
    game_key: str,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    use_seed_roster: bool = True,
) -> list[str]:
    return [
        build_command(
            manifest,
            game_key=key,
            output_dir=output_dir,
            use_seed_roster=use_seed_roster,
        )
        for key in _game_keys(manifest, game_key)
    ]


def summarize_analysis(
    game_key: str,
    analysis: dict[str, Any],
    *,
    analysis_json: str | None = None,
) -> dict[str, Any]:
    game_record = (
        analysis.get("game_record")
        if isinstance(analysis.get("game_record"), dict)
        else {}
    )
    roster_payload = game_record.get("players") or analysis.get("roster") or []
    players_found = [
        _normalize_player_entry(player)
        for player in roster_payload
        if isinstance(player, dict)
    ]
    review_items = analysis.get("review_items") or []
    counter_diagnostics = analysis.get("counter_stop_diagnostics") or []

    return {
        "game_key": game_key,
        "analysis_json": analysis_json,
        "vod_id": game_record.get("vod_id"),
        "game_index": game_record.get("game_index"),
        "requested_start_sec": analysis.get("requested_start_sec"),
        "detected_start_sec": game_record.get("start_sec"),
        "stop_sec": analysis.get("stop_sec") or game_record.get("end_sec"),
        "stop_reason": analysis.get("stop_reason"),
        "winner_team": game_record.get("winner_team"),
        "win_reason": game_record.get("win_reason"),
        "parse_confidence": game_record.get("parse_confidence"),
        "players_found": players_found,
        "player_count": len(players_found),
        "review_flags": [
            {
                "reason": item.get("reason"),
                "timestamp_sec": item.get("timestamp_sec"),
                "confidence": item.get("confidence"),
            }
            for item in review_items
            if isinstance(item, dict)
        ],
        "counter_diagnostics": counter_diagnostics,
        "last_counter_diagnostic": counter_diagnostics[-1] if counter_diagnostics else None,
        "validation_inputs": analysis.get("validation_inputs") or {},
    }


def aggregate_game_summaries(game_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    player_stats: dict[str, dict[str, Any]] = {}

    for game in game_summaries:
        winner_team_value = game.get("winner_team")
        winner_team = None if not winner_team_value else str(winner_team_value)
        players_in_game: dict[str, dict[str, Any]] = {}
        for player in game.get("players_found", []):
            if not isinstance(player, dict):
                continue
            key = _player_key(player)
            if not key:
                continue
            entry = players_in_game.setdefault(
                key,
                {
                    "player_name": key,
                    "display_name": player.get("display_name") or player.get("player_name") or key,
                    "teams": set(),
                    "roles": set(),
                },
            )
            if player.get("display_name") and not entry.get("display_name"):
                entry["display_name"] = player["display_name"]
            if player.get("team_color"):
                entry["teams"].add(str(player["team_color"]))
            if player.get("role"):
                entry["roles"].add(str(player["role"]))

        for key, player in players_in_game.items():
            stats = player_stats.setdefault(
                key,
                {
                    "player_name": key,
                    "display_name": player["display_name"],
                    "teams": set(),
                    "roles": set(),
                    "games_played": 0,
                    "wins": 0,
                    "losses": 0,
                    "unresolved": 0,
                    "ambiguous_team_games": 0,
                },
            )
            stats["teams"].update(player["teams"])
            stats["roles"].update(player["roles"])
            stats["games_played"] += 1
            teams = set(player["teams"])
            if not winner_team:
                stats["unresolved"] += 1
            elif len(teams) != 1:
                stats["unresolved"] += 1
                stats["ambiguous_team_games"] += 1
            elif winner_team in teams:
                stats["wins"] += 1
            else:
                stats["losses"] += 1

    rows: list[dict[str, Any]] = []
    for stats in player_stats.values():
        resolved = int(stats["wins"]) + int(stats["losses"])
        row = dict(stats)
        row["teams"] = sorted(stats["teams"])
        row["roles"] = sorted(stats["roles"])
        row["winrate"] = None if resolved == 0 else round(float(stats["wins"]) / resolved, 4)
        rows.append(row)

    rows.sort(key=lambda item: str(item["display_name"]).casefold())
    resolved_games = sum(1 for game in game_summaries if game.get("winner_team"))
    return {
        "report_type": "raw_track_record_winrates",
        "games": game_summaries,
        "players": rows,
        "totals": {
            "games": len(game_summaries),
            "resolved_games": resolved_games,
            "unresolved_games": len(game_summaries) - resolved_games,
            "players": len(rows),
        },
    }


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Raw Track Record Winrates",
        "",
        "| Player | Games Played | Wins | Losses | Unresolved | Winrate |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for player in summary.get("players", []):
        winrate = player.get("winrate")
        winrate_text = "n/a" if winrate is None else f"{float(winrate) * 100:.1f}%"
        lines.append(
            "| {player} | {games} | {wins} | {losses} | {unresolved} | {winrate} |".format(
                player=_markdown_cell(
                    str(player.get("display_name") or player.get("player_name") or "")
                ),
                games=player.get("games_played", 0),
                wins=player.get("wins", 0),
                losses=player.get("losses", 0),
                unresolved=player.get("unresolved", 0),
                winrate=winrate_text,
            )
        )

    lines.extend(
        [
            "",
            "## Games",
            "",
            "| Game | Stop Reason | Winner | Players Found | Review Flags |",
            "| --- | --- | --- | ---: | --- |",
        ]
    )
    for game in summary.get("games", []):
        review_flags = game.get("review_flags") or []
        reasons = [
            str(item.get("reason"))
            for item in review_flags
            if isinstance(item, dict) and item.get("reason")
        ]
        lines.append(
            "| {game} | {stop_reason} | {winner} | {players} | {review} |".format(
                game=_markdown_cell(str(game.get("game_key") or "")),
                stop_reason=_markdown_cell(str(game.get("stop_reason") or "")),
                winner=_markdown_cell(str(game.get("winner_team") or "unresolved")),
                players=game.get("player_count", 0),
                review=_markdown_cell("; ".join(reasons) if reasons else ""),
            )
        )
    return "\n".join(lines) + "\n"


def write_reports(summary: dict[str, Any], output_dir: str | Path) -> tuple[Path, Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    for game in summary.get("games", []):
        if not isinstance(game, dict) or not game.get("game_key"):
            continue
        game_summary_dir = output_path / str(game["game_key"])
        game_summary_dir.mkdir(parents=True, exist_ok=True)
        (game_summary_dir / "summary.json").write_text(
            json.dumps(game, indent=2),
            encoding="utf-8",
        )
    json_path = output_path / "winrates.json"
    markdown_path = output_path / "winrates.md"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    markdown_path.write_text(render_markdown(summary), encoding="utf-8")
    return json_path, markdown_path


def _normalize_player_entry(player: dict[str, Any]) -> dict[str, Any]:
    player_name = _normalize_name(
        str(player.get("player_name") or player.get("display_name") or "")
    )
    display_name = _collapse_spaces(
        str(player.get("display_name") or player.get("player_name") or "")
    )
    return {
        "player_name": player_name,
        "display_name": display_name,
        "team_color": player.get("team_color"),
        "role": player.get("role"),
    }


def _player_key(player: dict[str, Any]) -> str:
    return _normalize_name(str(player.get("player_name") or player.get("display_name") or ""))


def _normalize_name(value: str) -> str:
    return _collapse_spaces(value).casefold()


def _collapse_spaces(value: str) -> str:
    return " ".join(value.split())


def _markdown_cell(value: str) -> str:
    return value.replace("|", "\\|")


def _run_command(parts: list[str], *, env: dict[str, str], cwd: Path) -> None:
    subprocess.run(parts, cwd=str(cwd), env=env, check=True)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="config/validation_runs.json")
    parser.add_argument("--game-key", default="all", help="Game key from manifest, or 'all'.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--no-seed-roster",
        action="store_true",
        help="Do not pass per-game seed_json roster guidance to smoke.",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Execute raw smoke commands and write winrates. Default is print-only.",
    )
    parser.add_argument(
        "--aggregate-existing",
        action="store_true",
        help="Write winrates from existing per-game analysis.json files without running smoke.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    manifest_path = Path(args.manifest)
    manifest = _load_manifest(manifest_path)
    root = manifest_path.resolve().parent.parent
    output_dir = Path(args.output_dir)
    env = dict(os.environ, FFMPEG_HWACCEL="off")
    selected_game_keys = _game_keys(manifest, args.game_key)
    use_seed_roster = not args.no_seed_roster

    if not args.aggregate_existing:
        for game_key in selected_game_keys:
            print(f"# {game_key}")
            print(
                build_command(
                    manifest,
                    game_key=game_key,
                    output_dir=output_dir,
                    use_seed_roster=use_seed_roster,
                )
            )
            if args.run:
                game_dir = _game_output_dir(output_dir, game_key)
                game_dir.mkdir(parents=True, exist_ok=True)
                _run_command(
                    build_command_args(
                        manifest,
                        game_key=game_key,
                        output_dir=output_dir,
                        use_seed_roster=use_seed_roster,
                    ),
                    env=env,
                    cwd=root,
                )
            print()

    if not args.run and not args.aggregate_existing:
        return 0

    game_summaries: list[dict[str, Any]] = []
    for game_key in selected_game_keys:
        analysis_path = _game_output_dir(output_dir, game_key) / "analysis.json"
        analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
        if not isinstance(analysis, dict):
            raise TypeError(f"{analysis_path} must contain a JSON object")
        game_summaries.append(
            summarize_analysis(game_key, analysis, analysis_json=str(analysis_path))
        )

    summary = aggregate_game_summaries(game_summaries)
    _, markdown_path = write_reports(summary, output_dir)
    print(markdown_path.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
