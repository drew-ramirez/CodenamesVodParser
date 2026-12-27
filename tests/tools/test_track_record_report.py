from __future__ import annotations

import json
from pathlib import Path

from app.tools.track_record_report import (
    aggregate_game_summaries,
    build_command,
    build_command_args,
    render_markdown,
    summarize_analysis,
    write_reports,
)


def _manifest() -> dict:
    return {
        "truth_json": "config/manual_truth/games.json",
        "roi_config": "config/rois.example.json",
        "vod_url": "https://www.twitch.tv/videos/2754542837",
        "defaults": {
            "chunk_duration": 30,
            "idle_fps": 0.5,
            "active_fps": 1,
            "ocr_backend": "easyocr",
            "ocr_device": "cpu",
            "debug_mode": "lean",
            "parse_goal": "stats",
            "visible_log_mode": "semantic_fast",
            "selector_attribution": True,
            "selector_window_sec": 1.5,
            "selector_fps": 4,
            "checkpoint_interval": 30,
            "stream_quality": "best",
            "ffmpeg_path": "C:/ffmpeg/bin/ffmpeg.exe",
            "process_timeout": 3600,
            "vod_cache_dir": "build/vod-cache",
            "cache_policy": "read",
        },
        "games": {
            "game1": {
                "start": 450,
                "duration": 970,
                "seed_json": "config/manual_seeds/game1.json",
                "output_dir": "build/validation/seeded-game1",
                "vod_id": "2754542837",
                "game_index": 1,
            }
        },
    }


def _player(display_name: str, team_color: str, role: str) -> dict:
    return {
        "player_name": display_name.casefold(),
        "display_name": display_name,
        "team_color": team_color,
        "role": role,
    }


def _analysis(
    *,
    winner_team: str | None,
    players: list[dict],
    stop_reason: str = "counter_zero",
) -> dict:
    return {
        "requested_start_sec": 10.0,
        "stop_sec": 42.0,
        "stop_reason": stop_reason,
        "game_record": {
            "vod_id": "vod",
            "game_index": 1,
            "start_sec": 12.0,
            "end_sec": 42.0,
            "winner_team": winner_team,
            "win_reason": "counter_zero" if winner_team else None,
            "parse_confidence": 0.98 if winner_team else 0.25,
            "players": players,
            "turns": [],
        },
        "review_items": []
        if winner_team
        else [
            {
                "reason": "Winner could not be determined in track_record parse",
                "timestamp_sec": 42.0,
                "confidence": 0.25,
            }
        ],
        "counter_stop_diagnostics": [
            {
                "timestamp_sec": 42.0,
                "left": {"confirmed_zero": winner_team == "blue"},
                "right": {"confirmed_zero": winner_team == "red"},
            }
        ]
        if winner_team
        else [],
        "validation_inputs": {
            "parse_goal": "track_record",
            "uses_seeded_roster": False,
            "uses_seeded_board_words": False,
            "uses_seeded_history": False,
        },
    }


def test_build_command_args_are_raw_smoke_only() -> None:
    manifest = _manifest()

    smoke_args = build_command_args(
        manifest,
        game_key="game1",
        output_dir="build/validation/track-record",
    )
    command = build_command(
        manifest,
        game_key="game1",
        output_dir="build/validation/track-record",
    )

    assert smoke_args[:3] == [smoke_args[0], "-m", "app.cli.smoke"]
    assert "--parse-goal" in smoke_args
    assert smoke_args[smoke_args.index("--parse-goal") + 1] == "track_record"
    assert "--output-json" in smoke_args
    assert smoke_args[smoke_args.index("--output-json") + 1].endswith("game1\\analysis.json")
    assert "--seed-analysis-json" in smoke_args
    assert (
        smoke_args[smoke_args.index("--seed-analysis-json") + 1]
        == "config/manual_seeds/game1.json"
    )
    assert "--seed-roster-only" in smoke_args
    assert "--seed-history-from-analysis" not in smoke_args
    assert "app.parsers.selectors.attribution" not in command
    assert "app.tools.reference_truth_compare" not in command
    assert "config/manual_truth/games.json" not in command


def test_build_command_args_can_disable_seed_roster_guidance() -> None:
    smoke_args = build_command_args(
        _manifest(),
        game_key="game1",
        output_dir="build/validation/track-record",
        use_seed_roster=False,
    )

    assert "--seed-analysis-json" not in smoke_args
    assert "--seed-roster-only" not in smoke_args


def test_aggregate_winrates_from_raw_track_record_outputs() -> None:
    summaries = [
        summarize_analysis(
            "game1",
            _analysis(
                winner_team="blue",
                players=[
                    _player("Drew", "blue", "operative"),
                    _player("Drew", "blue", "operative"),
                    _player("Ty", "blue", "spymaster"),
                    _player("Near", "red", "operative"),
                    _player("Cherry", "red", "spymaster"),
                ],
            ),
            analysis_json="build/validation/track-record/game1/analysis.json",
        ),
        summarize_analysis(
            "game2",
            _analysis(
                winner_team="red",
                players=[
                    _player("Drew", "red", "spymaster"),
                    _player("Near", "blue", "operative"),
                ],
            ),
        ),
        summarize_analysis(
            "game3",
            _analysis(
                winner_team=None,
                stop_reason="winner_banner",
                players=[
                    _player("Drew", "blue", "operative"),
                    _player("Cherry", "red", "spymaster"),
                ],
            ),
        ),
    ]

    summary = aggregate_game_summaries(summaries)
    players = {player["player_name"]: player for player in summary["players"]}

    assert summary["totals"] == {
        "games": 3,
        "resolved_games": 2,
        "unresolved_games": 1,
        "players": 4,
    }
    assert players["drew"]["games_played"] == 3
    assert players["drew"]["wins"] == 2
    assert players["drew"]["losses"] == 0
    assert players["drew"]["unresolved"] == 1
    assert players["drew"]["winrate"] == 1.0
    assert players["drew"]["roles"] == ["operative", "spymaster"]
    assert players["drew"]["teams"] == ["blue", "red"]
    assert players["near"]["games_played"] == 2
    assert players["near"]["wins"] == 0
    assert players["near"]["losses"] == 2
    assert players["near"]["winrate"] == 0.0
    assert players["cherry"]["games_played"] == 2
    assert players["cherry"]["losses"] == 1
    assert players["cherry"]["unresolved"] == 1
    assert summaries[2]["winner_team"] is None
    assert (
        summaries[2]["review_flags"][0]["reason"]
        == "Winner could not be determined in track_record parse"
    )


def test_write_reports_outputs_json_and_markdown() -> None:
    summary = aggregate_game_summaries(
        [
            summarize_analysis(
                "game1",
                _analysis(winner_team="blue", players=[_player("Drew", "blue", "operative")]),
            )
        ]
    )
    output_dir = Path("build/test-temp/track-record-report")

    json_path, markdown_path = write_reports(summary, output_dir)

    assert json.loads(json_path.read_text(encoding="utf-8"))["players"][0]["display_name"] == "Drew"
    game_summary_path = output_dir / "game1" / "summary.json"
    assert json.loads(game_summary_path.read_text(encoding="utf-8"))["winner_team"] == "blue"
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "| Drew | 1 | 1 | 0 | 0 | 100.0% |" in markdown
    assert render_markdown(summary) == markdown
