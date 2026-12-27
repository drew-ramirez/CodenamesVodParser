"""Concrete OCR backend adapters with lazy optional imports"""

from __future__ import annotations

from dataclasses import dataclass
import json
import inspect
import math
import os
import subprocess
import sys
from typing import Any, Literal

import numpy as np

from app.core.models import ImageBoundingBox, OCRDetection
from app.vision.array_utils import normalize_image_array
from app.vision.ocr.preprocessing import OCRBackend

OCR_PREFLIGHT_SENTINEL = "__OCR_PREFLIGHT__"
OCR_PREFLIGHT_PAYLOAD_ENV = "CODENAMES_OCR_PREFLIGHT_PAYLOAD"
OCR_PREFLIGHT_TIMEOUT_SEC = 60.0
OCR_PREFLIGHT_SCRIPT = """
import json
import os

from app.vision.ocr.backends import create_ocr_backend

payload = json.loads(os.environ[%r])
try:
    create_ocr_backend(payload["backend_name"], **payload["kwargs"])
except BaseException as exc:
    print(%r + json.dumps({
        "ok": False,
        "error_type": type(exc).__name__,
        "message": str(exc),
    }))
    raise SystemExit(1)

print(%r + json.dumps({"ok": True}))
""" % (OCR_PREFLIGHT_PAYLOAD_ENV, OCR_PREFLIGHT_SENTINEL, OCR_PREFLIGHT_SENTINEL)


class OCRBackendError(RuntimeError):
    """Raised when an OCR backend cannot be created or used."""


class OCRBackendPreflightError(OCRBackendError):
    """Raised when OCR backend initialization fails in the preflight subprocess."""


def create_ocr_backend(
    backend_name: Literal["paddle", "easyocr"] = "easyocr",
    **kwargs: Any,
) -> OCRBackend:
    """Create a concrete OCR backend by name."""

    if backend_name == "paddle":
        return PaddleOCRBackend(**kwargs)
    if backend_name == "easyocr":
        return EasyOCRBackend(**kwargs)
    raise ValueError(f"Unsupported OCR backend: {backend_name}")


def build_ocr_backend_kwargs(
    backend_name: Literal["paddle", "easyocr"],
    ocr_device: str | None,
) -> dict[str, object]:
    """Normalize CLI OCR device settings into backend-specific kwargs."""

    normalized_device = "cpu" if ocr_device is None else str(ocr_device).strip().lower()
    if backend_name == "easyocr":
        return {"gpu": normalized_device.startswith("gpu")}
    if backend_name == "paddle":
        return {"device": "gpu:0" if normalized_device == "gpu" else normalized_device}
    raise ValueError(f"Unsupported OCR backend: {backend_name}")


def preflight_ocr_backend(
    backend_name: Literal["paddle", "easyocr"] = "easyocr",
    *,
    timeout_sec: float = OCR_PREFLIGHT_TIMEOUT_SEC,
    python_executable: str | None = None,
    **kwargs: Any,
) -> None:
    """Fail fast if the OCR backend cannot initialize in a fresh subprocess."""

    payload = json.dumps({"backend_name": backend_name, "kwargs": kwargs})
    command = [python_executable or sys.executable, "-c", OCR_PREFLIGHT_SCRIPT]
    env = os.environ.copy()
    env[OCR_PREFLIGHT_PAYLOAD_ENV] = payload

    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
            env=env,
        )
    except subprocess.TimeoutExpired as exc:
        raise OCRBackendPreflightError(
            f"OCR backend preflight timed out after {timeout_sec:.1f}s for {backend_name}."
        ) from exc

    response = _parse_preflight_response(completed.stdout)
    if completed.returncode == 0 and response is not None and response.get("ok") is True:
        return

    if response is not None and response.get("ok") is False:
        error_type = str(response.get("error_type") or "RuntimeError")
        message = str(response.get("message") or "backend initialization failed")
        raise OCRBackendPreflightError(
            f"OCR backend preflight failed for {backend_name}: {error_type}: {message}"
        )

    detail = _last_nonempty_line(completed.stderr) or _last_nonempty_line(completed.stdout)
    raise OCRBackendPreflightError(
        _format_preflight_failure_message(
            backend_name=backend_name,
            returncode=completed.returncode,
            detail=detail,
        )
    )


def create_ocr_backend_with_preflight(
    backend_name: Literal["paddle", "easyocr"] = "easyocr",
    *,
    timeout_sec: float = OCR_PREFLIGHT_TIMEOUT_SEC,
    python_executable: str | None = None,
    **kwargs: Any,
) -> OCRBackend:
    """Preflight OCR initialization in a subprocess, then create the backend locally."""

    if not _should_skip_ocr_preflight(backend_name, kwargs):
        preflight_ocr_backend(
            backend_name,
            timeout_sec=timeout_sec,
            python_executable=python_executable,
            **kwargs,
        )
    return create_ocr_backend(backend_name, **kwargs)


def _should_skip_ocr_preflight(backend_name: str, kwargs: dict[str, Any]) -> bool:
    """Avoid double-initializing native GPU OCR stacks known to crash on Windows."""

    return backend_name == "easyocr" and bool(kwargs.get("gpu")) and sys.platform == "win32"


def _parse_preflight_response(stdout: str) -> dict[str, Any] | None:
    for line in reversed(stdout.splitlines()):
        if not line.startswith(OCR_PREFLIGHT_SENTINEL):
            continue
        payload = line.removeprefix(OCR_PREFLIGHT_SENTINEL)
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            return None
        if isinstance(parsed, dict):
            return parsed
    return None


def _last_nonempty_line(text: str) -> str | None:
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if stripped:
            return stripped
    return None


def _format_preflight_failure_message(*, backend_name: str, returncode: int, detail: str | None) -> str:
    message = (
        f"OCR backend preflight failed for {backend_name}: "
        f"{_describe_preflight_returncode(returncode)} (exit code {returncode})."
    )
    if detail:
        return f"{message} {detail}"
    return message


def _describe_preflight_returncode(returncode: int) -> str:
    normalized = returncode & 0xFFFFFFFF
    if returncode == -11:
        return "child process crashed with SIGSEGV"
    if normalized == 0xC0000005:
        return "child process crashed with a native access violation"
    if normalized == 0xC0000409:
        return "child process crashed with a native stack buffer overrun"
    if normalized == 0xC000001D:
        return "child process crashed with an illegal instruction"
    return "child process exited before reporting a backend initialization result"


@dataclass
class PaddleOCRBackend:
    """Adapter around `paddleocr.PaddleOCR`."""

    language: str = "en"
    use_angle_cls: bool = False
    device: str | None = None
    _client: Any | None = None

    def __post_init__(self) -> None:
        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:
            raise OCRBackendError(
                "PaddleOCR is not installed. Install `paddleocr` to use the paddle backend."
            ) from exc
        kwargs: dict[str, Any] = {
            "lang": self.language,
            "use_angle_cls": self.use_angle_cls,
        }
        if self.device is not None:
            kwargs["device"] = self.device
        self._client = PaddleOCR(**kwargs)

    def detect_text(
        self,
        image: np.ndarray,
        *,
        hint: str | None = None,
    ) -> list[OCRDetection]:
        del hint
        if self._client is None:
            raise OCRBackendError("PaddleOCR backend was not initialized")
        image = normalize_image_array(image)
        rgb_image = image[:, :, ::-1] if image.ndim == 3 and image.shape[2] == 3 else image
        if hasattr(self._client, "predict"):
            raw_results = self._client.predict(
                rgb_image,
                use_textline_orientation=self.use_angle_cls,
            )
            return self._normalize_predict_results(raw_results)

        raw_results = self._client.ocr(rgb_image, cls=self.use_angle_cls)
        return self._normalize_legacy_results(raw_results)

    def _normalize_predict_results(self, raw_results: Any) -> list[OCRDetection]:
        detections: list[OCRDetection] = []
        for item in raw_results or []:
            payload = self._coerce_payload(item)
            if payload is None:
                continue

            texts = self._first_present(payload.get("rec_text"), payload.get("rec_texts"), [])
            scores = self._first_present(payload.get("rec_score"), payload.get("rec_scores"), [])
            polygons = self._first_present(payload.get("dt_polys"), payload.get("rec_polys"), [])

            text_items = self._ensure_list(texts)
            score_items = self._ensure_list(scores)
            polygon_items = self._ensure_list(polygons)
            count = min(len(text_items), len(score_items), len(polygon_items))

            for index in range(count):
                points = polygon_items[index]
                if points is None:
                    continue
                if hasattr(points, "size"):
                    if int(points.size) == 0:
                        continue
                elif len(points) == 0:
                    continue
                xs = [int(round(point[0])) for point in points]
                ys = [int(round(point[1])) for point in points]
                detections.append(
                    OCRDetection(
                        text=str(text_items[index]),
                        confidence=self._normalize_confidence(score_items[index]),
                        box=ImageBoundingBox(
                            left=min(xs),
                            top=min(ys),
                            right=max(xs),
                            bottom=max(ys),
                        ),
                    )
                )
        return detections

    def _normalize_legacy_results(self, raw_results: Any) -> list[OCRDetection]:
        detections: list[OCRDetection] = []
        for line in raw_results or []:
            for item in line or []:
                points, text_conf = item
                text, confidence = text_conf
                xs = [int(round(point[0])) for point in points]
                ys = [int(round(point[1])) for point in points]
                detections.append(
                    OCRDetection(
                        text=str(text),
                        confidence=self._normalize_confidence(confidence),
                        box=ImageBoundingBox(
                            left=min(xs),
                            top=min(ys),
                            right=max(xs),
                            bottom=max(ys),
                        ),
                    )
                )
        return detections

    @staticmethod
    def _coerce_payload(item: Any) -> dict[str, Any] | None:
        if isinstance(item, dict):
            payload = item.get("res", item)
            return payload if isinstance(payload, dict) else None
        if hasattr(item, "res"):
            payload = getattr(item, "res")
            return payload if isinstance(payload, dict) else None
        if hasattr(item, "to_dict"):
            converted = item.to_dict()
            if isinstance(converted, dict):
                payload = converted.get("res", converted)
                return payload if isinstance(payload, dict) else None
        return None

    @staticmethod
    def _ensure_list(value: Any) -> list[Any]:
        if value is None:
            return []
        if hasattr(value, "tolist"):
            converted = value.tolist()
            if isinstance(converted, list):
                return converted
            return [converted]
        if isinstance(value, list):
            return value
        if isinstance(value, tuple):
            return list(value)
        return [value]

    @staticmethod
    def _first_present(*values: Any) -> Any:
        for value in values:
            if value is not None:
                return value
        return None

    @staticmethod
    def _normalize_confidence(value: Any) -> float:
        try:
            confidence = float(value)
        except (TypeError, ValueError):
            return 0.0

        if not math.isfinite(confidence):
            return 0.0
        if 0.0 <= confidence <= 1.0:
            return confidence
        if 1.0 < confidence <= 100.0:
            return confidence / 100.0
        return 0.0


@dataclass
class EasyOCRBackend:
    """Adapter around `easyocr.Reader`."""

    language: str = "en"
    gpu: bool = False
    _reader: Any | None = None
    _easyocr_module: Any | None = None

    def __post_init__(self) -> None:
        try:
            import easyocr
        except ImportError as exc:
            raise OCRBackendError(
                "EasyOCR is not installed. Install `easyocr` to use the easyocr backend."
            ) from exc
        self._easyocr_module = easyocr
        self._reader = self._create_reader(gpu=self.gpu)

    def detect_text(
        self,
        image: np.ndarray,
        *,
        hint: str | None = None,
    ) -> list[OCRDetection]:
        if self._reader is None:
            raise OCRBackendError("EasyOCR backend was not initialized")
        image = normalize_image_array(image)
        rgb_image = image[:, :, ::-1] if image.ndim == 3 and image.shape[2] == 3 else image
        readtext_kwargs = self._build_readtext_kwargs(hint)
        try:
            raw_results = self._reader.readtext(rgb_image, **readtext_kwargs)
        except RuntimeError as exc:
            if not self._should_fallback_to_cpu(exc):
                raise
            self.gpu = False
            self._reader = self._create_reader(gpu=False)
            raw_results = self._reader.readtext(rgb_image, **readtext_kwargs)
        detections: list[OCRDetection] = []
        for item in raw_results or []:
            points, text, confidence = item
            xs = [max(0, int(round(point[0]))) for point in points]
            ys = [max(0, int(round(point[1]))) for point in points]
            detections.append(
                OCRDetection(
                    text=str(text),
                    confidence=float(confidence),
                    box=ImageBoundingBox(
                        left=min(xs),
                        top=min(ys),
                        right=max(xs),
                        bottom=max(ys),
                    ),
                )
            )
        return detections

    def _create_reader(self, *, gpu: bool) -> Any:
        if self._easyocr_module is None:
            raise OCRBackendError("EasyOCR backend was not initialized")
        return self._easyocr_module.Reader([self.language], gpu=gpu)

    def _build_readtext_kwargs(self, hint: str | None) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"detail": 1}
        hint_key = (hint or "").casefold()
        if any(token in hint_key for token in ("left_counter", "right_counter", "center_clue_count")):
            kwargs.update(
                allowlist="0123456789INF\u221eIL|",
                contrast_ths=0.05,
                text_threshold=0.45,
                low_text=0.2,
            )
        elif hint_key.startswith("board:") or any(
            token in hint_key for token in ("top_banner", "center_clue_banner", "setup_panel", "end_banner")
        ):
            kwargs.update(
                allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz -'",
                contrast_ths=0.08,
                text_threshold=0.5,
                low_text=0.25,
            )
        elif any(
            token in hint_key
            for token in (
                "selector_name:",
                "selector_refs:",
                "blue:operative:",
                "blue:spymaster:",
                "red:operative:",
                "red:spymaster:",
            )
        ):
            kwargs.update(
                allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_ -'",
                contrast_ths=0.06,
                text_threshold=0.45,
                low_text=0.2,
            )
        elif hint_key.startswith("game_log:"):
            kwargs.update(self._game_log_readtext_kwargs(hint_key))
        elif "game_log" in hint_key or hint_key.startswith("selector_probe:"):
            kwargs.update(
                allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_ -'",
                contrast_ths=0.06,
                text_threshold=0.45,
                low_text=0.2,
            )
        elif hint_key.startswith("selector_chip:"):
            kwargs.update(
                allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_ -'",
                contrast_ths=0.06,
                text_threshold=0.4,
                low_text=0.2,
            )

        return self._filter_supported_readtext_kwargs(kwargs)

    def _game_log_readtext_kwargs(self, hint_key: str) -> dict[str, Any]:
        field_name = hint_key.split(":")[-1]
        if field_name in {"count", "bubble", "count_bubble"}:
            return {
                "allowlist": "0123456789INF\u221eIL|",
                "contrast_ths": 0.05,
                "text_threshold": 0.42,
                "low_text": 0.18,
            }
        if field_name in {"player", "name", "selector", "support_player"}:
            return {
                "allowlist": "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_ -'",
                "contrast_ths": 0.06,
                "text_threshold": 0.45,
                "low_text": 0.2,
            }
        return {
            "allowlist": "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_ -'",
            "contrast_ths": 0.06,
            "text_threshold": 0.45,
            "low_text": 0.2,
        }

    def _filter_supported_readtext_kwargs(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        if self._reader is None:
            return kwargs
        try:
            signature = inspect.signature(self._reader.readtext)
        except (TypeError, ValueError):
            return kwargs
        supported = set(signature.parameters)
        return {key: value for key, value in kwargs.items() if key in supported}

    @staticmethod
    def _should_fallback_to_cpu(exc: RuntimeError) -> bool:
        message = str(exc).lower()
        return "cuda error" in message or "illegal memory access" in message
