from __future__ import annotations

from app.tools.validation_commands import build_command_args, build_commands


def test_build_commands_includes_checkpoint_and_compare_paths() -> None:
    manifest = {
        "truth_json": "config/manual_truth/games.json",
        "roi_config": "config/rois.example.json",
        "vod_url": "debug_snapshots/clips/games-0-650.ts",
        "defaults": {
            "chunk_duration": 30,
            "idle_fps": 0.5,
            "active_fps": 1,
            "ocr_backend": "easyocr",
            "ocr_device": "cpu",
            "debug_mode": "lean",
            "visible_log_mode": "semantic_fast",
            "checkpoint_interval": 30,
            "vod_cache_dir": "build/vod-cache",
            "cache_policy": "read",
        },
        "games": {
            "game1": {
                "start": 390,
                "duration": 260,
                "seed_json": "config/manual_seeds/game1.json",
                "output_dir": "build/validation/game1-current",
            }
        },
    }

    smoke_command, compare_command = build_commands(manifest, game_key="game1")

    assert "--checkpoint-json build/validation/game1-current\\checkpoint.json" in smoke_command
    assert "--seed-analysis-json config/manual_seeds/game1.json" in smoke_command
    assert "--parse-goal stats" in smoke_command
    assert "--visible-log-mode semantic_fast" in smoke_command
    assert "--vod-cache-dir build/vod-cache" in smoke_command
    assert "--cache-policy read" in smoke_command
    assert "--game-key game1" in compare_command
    assert "--output-md build/validation/game1-current\\truth-report.md" in compare_command


def test_build_command_args_are_subprocess_safe() -> None:
    manifest = {
        "truth_json": "config/manual_truth/games.json",
        "roi_config": "config/rois.example.json",
        "vod_url": "debug_snapshots/clips/games-0-650.ts",
        "defaults": {
            "chunk_duration": 30,
            "idle_fps": 0.5,
            "active_fps": 1,
            "ocr_backend": "easyocr",
            "ocr_device": "cpu",
            "debug_mode": "lean",
            "checkpoint_interval": 30,
        },
        "games": {
            "game1": {
                "start": 390,
                "duration": 260,
                "seed_json": "config/manual_seeds/game1.json",
                "output_dir": "build/validation/game1-current",
            }
        },
    }

    smoke_args, compare_args = build_command_args(manifest, game_key="game1")

    assert smoke_args[:3] == [smoke_args[0], "-m", "app.cli.smoke"]
    assert "--visible-log-mode" in smoke_args
    assert "semantic_fast" in smoke_args
    assert "--parse-goal" in smoke_args
    assert "stats" in smoke_args
    assert "--checkpoint-json" in smoke_args
    assert "--seed-history-from-analysis" not in smoke_args
    assert compare_args[:3] == [compare_args[0], "-m", "app.tools.reference_truth_compare"]
