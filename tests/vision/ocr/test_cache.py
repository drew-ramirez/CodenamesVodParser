from __future__ import annotations

import numpy as np

from app.core.models import ImageBoundingBox, OCRDetection
from app.vision.ocr.cache import FrameScopedOCRCache, OCRRuntimeMetrics, SharedOCRCache


class EasyOCRCountingBackend:
    def __init__(self) -> None:
        self.calls = 0

    def detect_text(self, image: np.ndarray, *, hint: str | None = None) -> list[OCRDetection]:
        self.calls += 1
        return [
            OCRDetection(
                text=f"{hint or 'none'}:{self.calls}",
                confidence=0.9,
                box=ImageBoundingBox(left=1, top=1, right=10, bottom=10),
            )
        ]


def test_frame_scoped_ocr_cache_reuses_exact_image_and_hint() -> None:
    backend = EasyOCRCountingBackend()
    metrics = OCRRuntimeMetrics()
    cache = FrameScopedOCRCache(backend, metrics=metrics, frame_token="1")
    image = np.zeros((10, 10, 3), dtype=np.uint8)

    first = cache.detect_text(image, hint="top_banner")
    second = cache.detect_text(image.copy(), hint="top_banner")

    assert backend.calls == 1
    assert first[0].text == second[0].text
    assert metrics.cache_misses == 1
    assert metrics.cache_hits == 1


def test_frame_scoped_ocr_cache_separates_hints() -> None:
    backend = EasyOCRCountingBackend()
    cache = FrameScopedOCRCache(backend, frame_token="1")
    image = np.zeros((10, 10, 3), dtype=np.uint8)

    cache.detect_text(image, hint="top_banner")
    cache.detect_text(image, hint="game_log")

    assert backend.calls == 2


def test_shared_ocr_cache_reuses_exact_image_across_frame_scopes() -> None:
    backend = EasyOCRCountingBackend()
    metrics = OCRRuntimeMetrics()
    shared_cache = SharedOCRCache()
    image = np.zeros((10, 10, 3), dtype=np.uint8)

    first_frame = FrameScopedOCRCache(
        backend,
        metrics=metrics,
        frame_token="1",
        shared_cache=shared_cache,
    )
    second_frame = FrameScopedOCRCache(
        backend,
        metrics=metrics,
        frame_token="2",
        shared_cache=shared_cache,
    )

    first = first_frame.detect_text(image, hint="top_banner")
    second = second_frame.detect_text(image.copy(), hint="top_banner")

    assert backend.calls == 1
    assert first[0].text == second[0].text
    assert metrics.cache_misses == 1
    assert metrics.cache_hits == 1
