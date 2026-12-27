"""Pure board-reveal sampling and color-stat helpers."""

from __future__ import annotations

import numpy as np

from app.core.models import BoardCell, BoardState, CardColor
from app.infra.roi_config import ROIConfig, crop_roi


def capture_board_reveal_baseline(
    frame: np.ndarray,
    roi_config: ROIConfig,
    board_state: BoardState,
) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]:
    board_frame = crop_roi(frame, roi_config.require("board_region"))
    baseline: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for cell in board_state.cells:
        sample = sample_board_cell_surface(board_frame, cell.box)
        baseline[(cell.row, cell.col)] = cell_color_statistics(sample)
    return baseline


def sample_board_cell_surface(board_frame: np.ndarray, box: BoardCell | object) -> np.ndarray:
    cell_frame = board_frame[box.top : box.bottom, box.left : box.right]
    height, width = cell_frame.shape[:2]
    if height <= 0 or width <= 0:
        return cell_frame.copy()
    top = max(int(round(height * 0.16)), 0)
    bottom = max(int(round(height * 0.48)), top + 1)
    left = max(int(round(width * 0.18)), 0)
    right = max(int(round(width * 0.82)), left + 1)
    return cell_frame[top:bottom, left:right].copy()


def cell_color_statistics(sample: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if sample.size == 0:
        return np.zeros(3, dtype=np.float32), np.zeros(3, dtype=np.float32)
    mean_bgr = sample.reshape(-1, sample.shape[-1]).mean(axis=0).astype(np.float32)
    hsv = np.asarray(detect_hsv(sample), dtype=np.float32)
    return mean_bgr, hsv


def detect_hsv(sample: np.ndarray) -> np.ndarray:
    import cv2

    hsv = cv2.cvtColor(sample, cv2.COLOR_BGR2HSV)
    return hsv.reshape(-1, hsv.shape[-1]).mean(axis=0)


def detect_revealed_card_color(
    sample: np.ndarray,
    baseline_stats: tuple[np.ndarray, np.ndarray],
) -> CardColor | None:
    if sample.size == 0:
        return None

    mean_bgr, mean_hsv = cell_color_statistics(sample)
    baseline_bgr, baseline_hsv = baseline_stats
    delta_bgr = float(np.linalg.norm(mean_bgr - baseline_bgr))
    delta_hsv = float(np.linalg.norm(mean_hsv - baseline_hsv))
    if delta_bgr < 48.0 and delta_hsv < 44.0:
        return None

    blue, green, red = map(float, mean_bgr[:3])
    hue, saturation, value = map(float, mean_hsv[:3])
    if red > blue + 40.0 and red > green + 25.0 and saturation > 110.0:
        return CardColor.RED
    strong_blue = saturation > 95.0
    muted_high_delta_blue = saturation > 80.0 and delta_bgr > 140.0
    if (
        blue > red + 28.0
        and blue > green + 15.0
        and 75.0 <= hue <= 135.0
        and (strong_blue or muted_high_delta_blue)
    ):
        return CardColor.BLUE
    if value < 70.0 and saturation < 125.0:
        return CardColor.BLACK
    return CardColor.NEUTRAL


def score_board_reveal_candidate(
    sample: np.ndarray,
    baseline_stats: tuple[np.ndarray, np.ndarray],
    current_color: CardColor,
) -> float:
    mean_bgr, mean_hsv = cell_color_statistics(sample)
    baseline_bgr, baseline_hsv = baseline_stats
    delta_bgr = float(np.linalg.norm(mean_bgr - baseline_bgr))
    delta_hsv = float(np.linalg.norm(mean_hsv - baseline_hsv))
    delta_score = min(1.0, max(delta_bgr / 120.0, delta_hsv / 90.0))

    blue, green, red = map(float, mean_bgr[:3])
    _, saturation, value = map(float, mean_hsv[:3])
    if current_color is CardColor.BLUE:
        dominant_margin = max(0.0, blue - max(red, green))
        return min(0.96, 0.58 + (delta_score * 0.18) + min(0.2, dominant_margin / 220.0))
    if current_color is CardColor.RED:
        dominant_margin = max(0.0, red - max(blue, green))
        return min(0.96, 0.58 + (delta_score * 0.18) + min(0.2, dominant_margin / 220.0))
    if current_color is CardColor.BLACK:
        darkness = max(0.0, 1.0 - (value / 90.0))
        return min(0.95, 0.62 + (delta_score * 0.15) + (darkness * 0.12))

    balance = max(0.0, 1.0 - (abs(red - blue) / 110.0))
    muted = max(0.0, 1.0 - (saturation / 180.0))
    return min(0.8, 0.45 + (delta_score * 0.12) + (balance * 0.08) + (muted * 0.08))
