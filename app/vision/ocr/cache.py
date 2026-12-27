"""Frame-scoped OCR caching and lightweight metrics."""

from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from hashlib import blake2s
from typing import Sequence

import numpy as np

from app.core.models import OCRDetection
from app.vision.ocr.preprocessing import OCRBackend


@dataclass(slots=True)
class OCRRuntimeMetrics:
    backend_calls: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    frames: int = 0
    log_parse_calls: int = 0
    visible_log_skips: int = 0
    visible_log_parses: int = 0
    counter_observation_calls: int = 0
    visible_log_parse_reasons: Counter[str] = field(default_factory=Counter)
    hints: Counter[str] = field(default_factory=Counter)

    def as_dict(self) -> dict[str, object]:
        return {
            "backend_calls": self.backend_calls,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "frames": self.frames,
            "log_parse_calls": self.log_parse_calls,
            "visible_log_skips": self.visible_log_skips,
            "visible_log_parses": self.visible_log_parses,
            "counter_observation_calls": self.counter_observation_calls,
            "visible_log_parse_reasons": dict(sorted(self.visible_log_parse_reasons.items())),
            "hints": dict(sorted(self.hints.items())),
        }


class FrameScopedOCRCache:
    """Cache exact OCR backend calls for one sampled frame."""

    def __init__(
        self,
        backend: OCRBackend,
        *,
        metrics: OCRRuntimeMetrics | None = None,
        frame_token: str | None = None,
        shared_cache: "SharedOCRCache | None" = None,
    ) -> None:
        self._backend = backend
        self._metrics = metrics
        self._frame_token = frame_token or "frame"
        self._shared_cache = shared_cache if _backend_supports_shared_cache(backend) else None
        self._cache: dict[tuple[str, str | None, str], list[OCRDetection]] = {}

    def detect_text(
        self,
        image: np.ndarray,
        *,
        hint: str | None = None,
    ) -> Sequence[OCRDetection]:
        digest = _image_digest(image)
        shared_key = (self._backend_type_id(), hint, digest)
        cache_key = (self._backend_id(), hint, digest)
        hint_key = hint or "<none>"
        if cache_key in self._cache:
            if self._metrics is not None:
                self._metrics.cache_hits += 1
                self._metrics.hints[f"hit:{hint_key}"] += 1
            return [item.model_copy(deep=True) for item in self._cache[cache_key]]
        if self._shared_cache is not None and (shared_detections := self._shared_cache.get(shared_key)) is not None:
            if self._metrics is not None:
                self._metrics.cache_hits += 1
                self._metrics.hints[f"hit:{hint_key}"] += 1
            self._cache[cache_key] = [item.model_copy(deep=True) for item in shared_detections]
            return [item.model_copy(deep=True) for item in shared_detections]

        if self._metrics is not None:
            self._metrics.cache_misses += 1
            self._metrics.backend_calls += 1
            self._metrics.hints[f"miss:{hint_key}"] += 1
        detections = [item.model_copy(deep=True) for item in self._backend.detect_text(image, hint=hint)]
        self._cache[cache_key] = [item.model_copy(deep=True) for item in detections]
        if self._shared_cache is not None:
            self._shared_cache.put(shared_key, detections)
        return detections

    def _backend_id(self) -> str:
        return f"{type(self._backend).__module__}.{type(self._backend).__qualname__}:{self._frame_token}"

    def _backend_type_id(self) -> str:
        return f"{type(self._backend).__module__}.{type(self._backend).__qualname__}"


class SharedOCRCache:
    """Small LRU cache for exact OCR inputs shared across sampled frames."""

    def __init__(self, *, max_entries: int = 512) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be > 0")
        self._max_entries = max_entries
        self._cache: OrderedDict[tuple[str, str | None, str], list[OCRDetection]] = OrderedDict()

    def get(self, key: tuple[str, str | None, str]) -> list[OCRDetection] | None:
        detections = self._cache.get(key)
        if detections is None:
            return None
        self._cache.move_to_end(key)
        return [item.model_copy(deep=True) for item in detections]

    def put(self, key: tuple[str, str | None, str], detections: Sequence[OCRDetection]) -> None:
        self._cache[key] = [item.model_copy(deep=True) for item in detections]
        self._cache.move_to_end(key)
        while len(self._cache) > self._max_entries:
            self._cache.popitem(last=False)


def _image_digest(image: np.ndarray) -> str:
    hasher = blake2s(digest_size=16)
    hasher.update(str(image.shape).encode("ascii"))
    hasher.update(str(image.dtype).encode("ascii"))
    hasher.update(np.ascontiguousarray(image).view(np.uint8))
    return hasher.hexdigest()


def _backend_supports_shared_cache(backend: OCRBackend) -> bool:
    current: object | None = backend
    seen_ids: set[int] = set()
    while current is not None and id(current) not in seen_ids:
        seen_ids.add(id(current))
        if "easyocr" in type(current).__name__.casefold():
            return True
        current = getattr(current, "_backend", None)
    return False
