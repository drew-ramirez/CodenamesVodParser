from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

import app.vision.detection.frame_detectors as frame_detectors_module
from app.vision.detection.frame_detectors import (
    CounterObservation,
    detect_assassin_in_events,
    has_play_next_game,
    make_board_fingerprint,
    parse_counter_observation,
    parse_counter_value,
    parse_game_counters,
    setup_screen_visible,
    winner_banner_visible,
)
from app.core.models import CardColor, ImageBoundingBox, OCRDetection
from app.infra.roi_config import ROIConfig, load_roi_config


class FakeOCRBackend:
    def __init__(self, responses: dict[str, list[OCRDetection]]) -> None:
        self.responses = responses

    def detect_text(self, image: np.ndarray, *, hint: str | None = None) -> list[OCRDetection]:
        assert image.size > 0
        return list(self.responses.get(hint or "", []))


def _startup_image(filename: str, *, full_frame: bool = False) -> np.ndarray:
    for run in ("smoke", "full-780-no-hwdecode-log", "full-780-safer-rerun-2"):
        path = Path("build/debug/game3") / run / filename
        if path.is_file():
            with Image.open(path) as image:
                return np.asarray(image.convert("RGB"))[:, :, ::-1].copy()

    # Reproduce the two closed loops that distinguish an eight from OCR's zero.
    counter = np.zeros((40, 40, 3), dtype=np.uint8)
    counter[4:36, 10:30] = 255
    counter[8:18, 14:26] = 0
    counter[22:32, 14:26] = 0
    if not full_frame:
        return counter

    # Center the counter in the example configuration's left panel.
    frame = np.zeros((600, 1000, 3), dtype=np.uint8)
    frame[243:283, 75:115] = counter
    return frame


def make_roi_config() -> ROIConfig:
    return ROIConfig.from_raw(
        {
            "left_team_panel": {"x": 0.0, "y": 0.0, "width": 0.18, "height": 1.0},
            "right_team_panel": {"x": 0.82, "y": 0.0, "width": 0.18, "height": 1.0},
            "board_region": {"x": 0.18, "y": 0.10, "width": 0.60, "height": 0.72},
            "game_log_region": {"x": 0.80, "y": 0.50, "width": 0.18, "height": 0.40},
            "left_counter_region": {"x": 0.05, "y": 0.35, "width": 0.05, "height": 0.08},
            "right_counter_region": {"x": 0.90, "y": 0.35, "width": 0.05, "height": 0.08},
            "top_banner_region": {"x": 0.18, "y": 0.0, "width": 0.60, "height": 0.10},
            "end_banner_region": {"x": 0.18, "y": 0.80, "width": 0.64, "height": 0.16},
        }
    )


def test_parse_counter_value_extracts_digits() -> None:
    counter = np.zeros((40, 40, 3), dtype=np.uint8)
    value = parse_counter_value(
        counter,
        FakeOCRBackend(
            {
                "left_counter": [
                    OCRDetection(
                        text=" 9 ",
                        confidence=0.95,
                        box=ImageBoundingBox(left=1, top=1, right=10, bottom=10),
                    )
                ]
            }
        ),
        hint="left_counter",
    )

    assert value == 9


def test_parse_game_counters_reads_both_sides() -> None:
    frame = np.zeros((600, 1000, 3), dtype=np.uint8)
    roi_config = make_roi_config()
    ocr_backend = FakeOCRBackend(
        {
            "left_counter": [
                OCRDetection(
                    text="0",
                    confidence=0.9,
                    box=ImageBoundingBox(left=1, top=1, right=8, bottom=10),
                )
            ],
            "right_counter": [
                OCRDetection(
                    text="1",
                    confidence=0.9,
                    box=ImageBoundingBox(left=1, top=1, right=8, bottom=10),
                )
            ],
        }
    )

    assert parse_game_counters(frame, roi_config, ocr_backend) == (0, 1)


def test_parse_game_counters_game3_startup_frame() -> None:
    frame = _startup_image("smoke-start-000000.000.png", full_frame=True)
    roi_config = load_roi_config("config/rois.example.json")
    ocr_backend = FakeOCRBackend(
        {
            "left_counter": [
                OCRDetection(
                    text="0",
                    confidence=0.94,
                    box=ImageBoundingBox(left=1, top=1, right=8, bottom=10),
                )
            ],
            "right_counter": [
                OCRDetection(
                    text="9",
                    confidence=0.95,
                    box=ImageBoundingBox(left=1, top=1, right=8, bottom=10),
                )
            ],
        }
    )

    assert parse_game_counters(frame, roi_config, ocr_backend) == (8, 9)


def test_parse_counter_observation_uses_counter_shape_fallback_for_game3_left_counter() -> None:
    counter = _startup_image("smoke-probe-left-counter-000000.000.png")
    observation = parse_counter_observation(
        counter,
        FakeOCRBackend(
            {
                "left_counter": [
                    OCRDetection(
                        text="0",
                        confidence=0.94,
                        box=ImageBoundingBox(left=1, top=1, right=8, bottom=10),
                    )
                ]
            }
        ),
        hint="left_counter",
    )

    assert isinstance(observation, CounterObservation)
    assert observation.value == 8
    assert observation.confidence >= 0.97
    assert observation.raw_text == "0"
    assert observation.variant_name is not None


def test_parse_counter_observation_uses_builtin_range_when_module_global_is_shadowed() -> None:
    counter = _startup_image("smoke-probe-left-counter-000000.000.png")
    had_range = hasattr(frame_detectors_module, "range")
    original_range = getattr(frame_detectors_module, "range", None)
    frame_detectors_module.range = 1
    try:
        observation = parse_counter_observation(
            counter,
            FakeOCRBackend(
                {
                    "left_counter": [
                        OCRDetection(
                            text="0",
                            confidence=0.94,
                            box=ImageBoundingBox(left=1, top=1, right=8, bottom=10),
                        )
                    ]
                }
            ),
            hint="left_counter",
        )
    finally:
        if had_range:
            frame_detectors_module.range = original_range
        else:
            delattr(frame_detectors_module, "range")

    assert observation.value == 8
    assert observation.confidence >= 0.97


def test_banner_detectors_use_targeted_ocr_regions() -> None:
    frame = np.ones((600, 1000, 3), dtype=np.uint8) * 255
    roi_config = make_roi_config()
    ocr_backend = FakeOCRBackend(
        {
            "end_banner": [
                OCRDetection(
                    text="Play next game",
                    confidence=0.99,
                    box=ImageBoundingBox(left=1, top=1, right=40, bottom=10),
                )
            ],
            "top_banner": [
                OCRDetection(
                    text="Game Settings",
                    confidence=0.99,
                    box=ImageBoundingBox(left=1, top=1, right=40, bottom=10),
                )
            ],
        }
    )

    assert has_play_next_game(frame, roi_config, ocr_backend)
    assert setup_screen_visible(frame, roi_config, ocr_backend)


def test_winner_banner_detector_recognizes_end_messages() -> None:
    frame = np.ones((600, 1000, 3), dtype=np.uint8) * 255
    roi_config = make_roi_config()
    ocr_backend = FakeOCRBackend(
        {
            "top_banner": [
                OCRDetection(
                    text="Opposing Team Wins!",
                    confidence=0.99,
                    box=ImageBoundingBox(left=1, top=1, right=80, bottom=12),
                )
            ]
        }
    )

    assert winner_banner_visible(frame, roi_config, ocr_backend)


def test_counter_digit_estimator_handles_empty_tiny_float_and_noncontiguous_masks() -> None:
    assert frame_detectors_module._estimate_counter_digit(np.zeros((0, 0, 3), dtype=np.uint8)) == (None, 0.0)
    assert frame_detectors_module._estimate_counter_digit(np.zeros((2, 2), dtype=np.uint8)) == (None, 0.0)
    noncontiguous = np.full((20, 20, 3), 255.0, dtype=np.float32)[::2, ::2]
    digit, confidence = frame_detectors_module._estimate_counter_digit(noncontiguous)
    assert digit in {None, 1, 8}
    assert 0.0 <= confidence <= 1.0
    assert frame_detectors_module._count_mask_holes(np.zeros((2, 2), dtype=bool)) == (0, [])


def test_make_board_fingerprint_changes_with_board_pixels() -> None:
    roi_config = make_roi_config()
    first = np.zeros((600, 1000, 3), dtype=np.uint8)
    second = first.copy()
    second[120:320, 220:620] = (255, 255, 255)

    assert make_board_fingerprint(first, roi_config) != make_board_fingerprint(second, roi_config)


def test_detect_assassin_in_events_returns_true_for_black() -> None:
    assert detect_assassin_in_events([CardColor.BLUE, CardColor.BLACK])
    assert not detect_assassin_in_events([CardColor.BLUE, CardColor.RED])
