import json
from pathlib import Path

import app.cli.smoke as smoke_cli
from app.cli.smoke import parse_time_offset
from app.core.models import PlayerRole, TeamColor
from app.runtime.smoke.runtime_models import SmokeParseResult


def test_parse_time_offset_accepts_hms_and_seconds() -> None:
    assert parse_time_offset("394") == 394.0
    assert parse_time_offset("00:06:34") == 394.0


def test_main_records_wall_clock_time(monkeypatch, capsys) -> None:
    output_dir = Path("build/test-temp/smoke-cli-runtime")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "analysis.json"
    monkeypatch.setattr(smoke_cli, "load_roi_config", lambda path: object())
    monkeypatch.setattr(smoke_cli, "create_ocr_backend_with_preflight", lambda *args, **kwargs: object())
    monkeypatch.setattr(smoke_cli, "VodSource", lambda **kwargs: object())
    monkeypatch.setattr(
        smoke_cli,
        "smoke_parse_game_cycle",
        lambda **kwargs: SmokeParseResult(
            vod_url=str(kwargs["vod_url"]),
            requested_start_sec=float(kwargs["start_sec"]),
            stop_sec=42.0,
            stop_reason="window_exhausted",
        ),
    )
    perf_counter_values = iter([100.0, 103.456])
    monkeypatch.setattr(smoke_cli, "perf_counter", lambda: next(perf_counter_values))

    exit_code = smoke_cli.main(
        [
            "--vod-url",
            "debug_snapshots/clips/game3-full.ts",
            "--start",
            "0",
            "--duration",
            "60",
            "--roi-config",
            "config/rois.example.json",
            "--output-json",
            str(output_path),
            "--quiet-progress",
        ]
    )

    assert exit_code == 0
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["wall_clock_sec"] == 3.456
    captured = capsys.readouterr()
    assert json.loads(captured.out)["wall_clock_sec"] == 3.456


def test_parse_goal_defaults_to_stats() -> None:
    parser = smoke_cli.build_arg_parser()

    args = parser.parse_args(["--vod-url", "debug_snapshots/clips/game3-full.ts", "--start", "0"])

    assert args.parse_goal == "stats"


def test_main_forwards_explicit_parse_goal(monkeypatch) -> None:
    captured_kwargs: dict[str, object] = {}

    monkeypatch.setattr(smoke_cli, "load_roi_config", lambda path: object())
    monkeypatch.setattr(smoke_cli, "create_ocr_backend_with_preflight", lambda *args, **kwargs: object())
    monkeypatch.setattr(smoke_cli, "VodSource", lambda **kwargs: object())

    def fake_smoke_parse_game_cycle(**kwargs):
        captured_kwargs.update(kwargs)
        return SmokeParseResult(
            vod_url=str(kwargs["vod_url"]),
            requested_start_sec=float(kwargs["start_sec"]),
            stop_sec=42.0,
            stop_reason="window_exhausted",
        )

    monkeypatch.setattr(smoke_cli, "smoke_parse_game_cycle", fake_smoke_parse_game_cycle)

    exit_code = smoke_cli.main(
        [
            "--vod-url",
            "debug_snapshots/clips/game3-full.ts",
            "--start",
            "0",
            "--parse-goal",
            "track_record",
            "--quiet-progress",
        ]
    )

    assert exit_code == 0
    assert captured_kwargs["parse_goal"] == "track_record"


def test_main_forwards_checkpoint_options(monkeypatch) -> None:
    output_dir = Path("build/test-temp/smoke-cli-checkpoint")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "analysis.json"
    checkpoint_path = output_dir / "checkpoint.json"
    captured_kwargs: dict[str, object] = {}

    monkeypatch.setattr(smoke_cli, "load_roi_config", lambda path: object())
    monkeypatch.setattr(smoke_cli, "create_ocr_backend_with_preflight", lambda *args, **kwargs: object())
    monkeypatch.setattr(smoke_cli, "VodSource", lambda **kwargs: object())

    def fake_smoke_parse_game_cycle(**kwargs):
        captured_kwargs.update(kwargs)
        checkpoint_callback = kwargs["checkpoint_callback"]
        assert checkpoint_callback is not None
        checkpoint_callback(
            SmokeParseResult(
                vod_url=str(kwargs["vod_url"]),
                requested_start_sec=float(kwargs["start_sec"]),
                stop_sec=12.0,
                stop_reason="window_exhausted",
            )
        )
        return SmokeParseResult(
            vod_url=str(kwargs["vod_url"]),
            requested_start_sec=float(kwargs["start_sec"]),
            stop_sec=42.0,
            stop_reason="window_exhausted",
        )

    monkeypatch.setattr(smoke_cli, "smoke_parse_game_cycle", fake_smoke_parse_game_cycle)

    exit_code = smoke_cli.main(
        [
            "--vod-url",
            "debug_snapshots/clips/game3-full.ts",
            "--start",
            "0",
            "--duration",
            "60",
            "--roi-config",
            "config/rois.example.json",
            "--output-json",
            str(output_path),
            "--checkpoint-json",
            str(checkpoint_path),
            "--checkpoint-interval",
            "7",
            "--quiet-progress",
        ]
    )

    assert exit_code == 0
    assert captured_kwargs["checkpoint_interval_sec"] == 7
    assert checkpoint_path.exists()
    assert json.loads(checkpoint_path.read_text(encoding="utf-8"))["stop_sec"] == 12.0


def test_main_loads_and_forwards_seed_analysis_inputs_without_history_by_default(monkeypatch) -> None:
    output_dir = Path("build/test-temp/smoke-cli-seeded")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "analysis.json"
    seed_path = output_dir / "seed.json"
    seed_path.write_text(
        json.dumps(
            {
                "roster": [
                    {
                        "display_name": "Ty",
                        "team_color": "blue",
                        "role": "spymaster",
                    },
                    {
                        "player_name": "Drew",
                        "display_name": "Drew",
                        "team_color": "blue",
                        "role": "operative",
                    },
                ],
                "board_words": [f"WORD{index}" for index in range(25)],
                "turns": [
                    {
                        "team_color": "blue",
                        "spymaster_name": "Ty",
                        "clue_text": "WORD0",
                        "clue_count": "2",
                        "timestamp_sec": 12.5,
                        "guesses": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    captured_kwargs: dict[str, object] = {}

    monkeypatch.setattr(smoke_cli, "load_roi_config", lambda path: object())
    monkeypatch.setattr(smoke_cli, "create_ocr_backend_with_preflight", lambda *args, **kwargs: object())
    monkeypatch.setattr(smoke_cli, "VodSource", lambda **kwargs: object())

    def fake_smoke_parse_game_cycle(**kwargs):
        captured_kwargs.update(kwargs)
        return SmokeParseResult(
            vod_url=str(kwargs["vod_url"]),
            requested_start_sec=float(kwargs["start_sec"]),
            stop_sec=42.0,
            stop_reason="window_exhausted",
        )

    monkeypatch.setattr(smoke_cli, "smoke_parse_game_cycle", fake_smoke_parse_game_cycle)

    exit_code = smoke_cli.main(
        [
            "--vod-url",
            "debug_snapshots/clips/game3-full.ts",
            "--start",
            "0",
            "--duration",
            "60",
            "--roi-config",
            "config/rois.example.json",
            "--output-json",
            str(output_path),
            "--seed-analysis-json",
            str(seed_path),
            "--quiet-progress",
        ]
    )

    assert exit_code == 0
    seeded_roster = captured_kwargs["seeded_roster"]
    assert seeded_roster is not None
    assert [entry.display_name for entry in seeded_roster] == ["Ty", "Drew"]
    assert [entry.player_name for entry in seeded_roster] == ["ty", "drew"]
    assert [entry.team_color for entry in seeded_roster] == [TeamColor.BLUE, TeamColor.BLUE]
    assert [entry.role for entry in seeded_roster] == [PlayerRole.SPYMASTER, PlayerRole.OPERATIVE]
    assert captured_kwargs["seeded_board_words"] == [f"WORD{index}" for index in range(25)]
    assert captured_kwargs["seeded_history"] is None


def test_main_can_load_only_seed_roster(monkeypatch) -> None:
    output_dir = Path("build/test-temp/smoke-cli-seeded-roster-only")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "analysis.json"
    seed_path = output_dir / "seed.json"
    seed_path.write_text(
        json.dumps(
            {
                "roster": [
                    {
                        "display_name": "Ty",
                        "team_color": "blue",
                        "role": "spymaster",
                    }
                ],
                "board_words": [f"WORD{index}" for index in range(25)],
                "turns": [
                    {
                        "team_color": "blue",
                        "spymaster_name": "Ty",
                        "clue_text": "WORD0",
                        "clue_count": "2",
                        "timestamp_sec": 12.5,
                        "guesses": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    captured_kwargs: dict[str, object] = {}

    monkeypatch.setattr(smoke_cli, "load_roi_config", lambda path: object())
    monkeypatch.setattr(smoke_cli, "create_ocr_backend_with_preflight", lambda *args, **kwargs: object())
    monkeypatch.setattr(smoke_cli, "VodSource", lambda **kwargs: object())

    def fake_smoke_parse_game_cycle(**kwargs):
        captured_kwargs.update(kwargs)
        return SmokeParseResult(
            vod_url=str(kwargs["vod_url"]),
            requested_start_sec=float(kwargs["start_sec"]),
            stop_sec=42.0,
            stop_reason="window_exhausted",
        )

    monkeypatch.setattr(smoke_cli, "smoke_parse_game_cycle", fake_smoke_parse_game_cycle)

    exit_code = smoke_cli.main(
        [
            "--vod-url",
            "debug_snapshots/clips/game3-full.ts",
            "--start",
            "0",
            "--duration",
            "60",
            "--roi-config",
            "config/rois.example.json",
            "--output-json",
            str(output_path),
            "--seed-analysis-json",
            str(seed_path),
            "--seed-roster-only",
            "--seed-history-from-analysis",
            "--quiet-progress",
        ]
    )

    assert exit_code == 0
    seeded_roster = captured_kwargs["seeded_roster"]
    assert seeded_roster is not None
    assert [entry.display_name for entry in seeded_roster] == ["Ty"]
    assert captured_kwargs["seeded_board_words"] is None
    assert captured_kwargs["seeded_history"] is None


def test_main_loads_seed_history_only_when_explicitly_enabled(monkeypatch) -> None:
    output_dir = Path("build/test-temp/smoke-cli-seeded-history")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "analysis.json"
    seed_path = output_dir / "seed.json"
    seed_path.write_text(
        json.dumps(
            {
                "roster": [
                    {
                        "display_name": "Ty",
                        "team_color": "blue",
                        "role": "spymaster",
                    }
                ],
                "board_words": [f"WORD{index}" for index in range(25)],
                "turns": [
                    {
                        "team_color": "blue",
                        "spymaster_name": "Ty",
                        "clue_text": "WORD0",
                        "clue_count": "2",
                        "timestamp_sec": 12.5,
                        "guesses": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    captured_kwargs: dict[str, object] = {}

    monkeypatch.setattr(smoke_cli, "load_roi_config", lambda path: object())
    monkeypatch.setattr(smoke_cli, "create_ocr_backend_with_preflight", lambda *args, **kwargs: object())
    monkeypatch.setattr(smoke_cli, "VodSource", lambda **kwargs: object())

    def fake_smoke_parse_game_cycle(**kwargs):
        captured_kwargs.update(kwargs)
        return SmokeParseResult(
            vod_url=str(kwargs["vod_url"]),
            requested_start_sec=float(kwargs["start_sec"]),
            stop_sec=42.0,
            stop_reason="window_exhausted",
        )

    monkeypatch.setattr(smoke_cli, "smoke_parse_game_cycle", fake_smoke_parse_game_cycle)

    exit_code = smoke_cli.main(
        [
            "--vod-url",
            "debug_snapshots/clips/game3-full.ts",
            "--start",
            "0",
            "--duration",
            "60",
            "--roi-config",
            "config/rois.example.json",
            "--output-json",
            str(output_path),
            "--seed-analysis-json",
            str(seed_path),
            "--seed-history-from-analysis",
            "--quiet-progress",
        ]
    )

    assert exit_code == 0
    seeded_history = captured_kwargs["seeded_history"]
    assert seeded_history is not None
    assert len(seeded_history) == 1
    assert seeded_history[0].event_type == "clue"
    assert seeded_history[0].clue_text == "WORD0"
