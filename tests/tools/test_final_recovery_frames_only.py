from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image

from app.parsers.board import estimate_board_cell_boxes
from app.tools import final_recovery_frames_only


def _save_frame(path: Path, frame_bgr: np.ndarray) -> None:
    Image.fromarray(frame_bgr[:, :, ::-1]).save(path)


def _paint_cell(frame_bgr: np.ndarray, box, color_bgr: tuple[int, int, int]) -> None:
    frame_bgr[box.top : box.bottom, box.left : box.right] = color_bgr


def test_frames_only_probe_prefers_repeated_active_team_reveals() -> None:
    root = Path("build/test-temp/final-recovery-frames-only") / uuid4().hex
    frames_dir = root / "frames"
    frames_dir.mkdir(parents=True)
    analysis_path = root / "analysis.json"
    roi_config_path = root / "rois.json"
    output_json_path = root / "probe-output.json"

    board_words = [
        "EUROPE",
        "RIFLE",
        "LOG",
        "FEVER",
        "ICDDECUAM",
        "RAIL",
        "THORN",
        "BRAIN",
        "SOCK",
        "CODE",
        "GROOM",
        "ANGEL",
        "PIT",
        "GREENHOUSE",
        "GOLDILOCK",
        "SEED",
        "SATELLITE",
        "WEB",
        "JEWELER",
        "STAFF",
        "OPERA",
        "LUMBERJACK",
        "PURSE",
        "SIGN",
        "STOCK",
    ]
    analysis_path.write_text(
        json.dumps(
            {
                "board_words": board_words,
                "game_record": {
                    "turns": [
                        {
                            "turn_index": 0,
                            "team_color": "blue",
                            "spymaster_name": "luke",
                            "clue_text": "PENETRATE",
                            "clue_count": "2",
                            "timestamp_sec": 720.0,
                            "guesses": [],
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    roi_config_path.write_text(
        json.dumps(
            {
                "regions": {
                    "left_team_panel": {"x": 0.0, "y": 0.0, "width": 0.1, "height": 0.1},
                    "right_team_panel": {"x": 0.9, "y": 0.0, "width": 0.1, "height": 0.1},
                    "board_region": {"x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0},
                    "game_log_region": {"x": 0.0, "y": 0.9, "width": 0.1, "height": 0.1},
                    "left_counter_region": {"x": 0.0, "y": 0.1, "width": 0.1, "height": 0.1},
                    "right_counter_region": {"x": 0.9, "y": 0.1, "width": 0.1, "height": 0.1},
                    "top_banner_region": {"x": 0.0, "y": 0.0, "width": 0.2, "height": 0.1},
                    "end_banner_region": {"x": 0.0, "y": 0.8, "width": 0.2, "height": 0.2},
                }
            }
        ),
        encoding="utf-8",
    )

    baseline_frame = np.full((500, 500, 3), fill_value=185, dtype=np.uint8)
    boxes = estimate_board_cell_boxes(baseline_frame)
    rail_box = boxes[5]
    thorn_box = boxes[6]
    brain_box = boxes[7]

    _save_frame(frames_dir / "frame-000700.000.png", baseline_frame)
    for timestamp_sec in range(735, 749):
        frame = baseline_frame.copy()
        _paint_cell(frame, rail_box, (250, 250, 250))
        _save_frame(frames_dir / f"frame-{timestamp_sec:010.3f}.png", frame)
    for timestamp_sec in range(749, 769):
        frame = baseline_frame.copy()
        _paint_cell(frame, rail_box, (255, 0, 0))
        if timestamp_sec < 767:
            _paint_cell(frame, thorn_box, (250, 250, 250))
        else:
            _paint_cell(frame, thorn_box, (255, 0, 0))
            _paint_cell(frame, brain_box, (0, 0, 255))
        _save_frame(frames_dir / f"frame-{timestamp_sec:010.3f}.png", frame)

    result = final_recovery_frames_only.run_probe(
        analysis_json_path=analysis_path,
        roi_config_path=roi_config_path,
        frames_dir=frames_dir,
        output_json_path=output_json_path,
        baseline_time_sec=700.0,
        scan_start_sec=735.0,
        scan_stop_sec=768.0,
        turn_index=None,
    )

    assert [guess["word"] for guess in result["selected_recovery_guesses"]] == ["RAIL", "THORN"]

    vote_by_word = {entry["word"]: entry for entry in result["vote_summary"]}
    assert vote_by_word["RAIL"]["selected_color"] == "blue"
    assert vote_by_word["THORN"]["selected_color"] == "blue"
    assert vote_by_word["BRAIN"]["selected_color"] == "red"
    assert vote_by_word["RAIL"]["selected_count"] == 20
    assert vote_by_word["THORN"]["selected_count"] == 2
    assert vote_by_word["BRAIN"]["selected_count"] == 2
    assert vote_by_word["THORN"]["late_flip_to_preferred_team"] is True
    assert vote_by_word["THORN"]["rank_score"] > vote_by_word["BRAIN"]["rank_score"]
    assert output_json_path.exists()


def test_frames_only_probe_source_avoids_ocr_runtime_imports() -> None:
    source = Path(final_recovery_frames_only.__file__).read_text(encoding="utf-8")

    for banned_name in (
        "create_ocr_backend",
        "parse_game_log",
        "_parse_center_clue_banner",
        "EasyOCR",
        "VodSource",
        "cycle.runner",
    ):
        assert banned_name not in source
