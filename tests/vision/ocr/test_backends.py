from __future__ import annotations

import sys
import types
import builtins
import subprocess

import numpy as np
import pytest

import app.vision.ocr.backends as ocr_backends
from app.vision.ocr.backends import (
    EasyOCRBackend,
    OCRBackendError,
    OCRBackendPreflightError,
    PaddleOCRBackend,
    build_ocr_backend_kwargs,
    create_ocr_backend,
    create_ocr_backend_with_preflight,
    preflight_ocr_backend,
)


def test_build_ocr_backend_kwargs_defaults_to_cpu_and_maps_backend_devices() -> None:
    assert build_ocr_backend_kwargs("easyocr", None) == {"gpu": False}
    assert build_ocr_backend_kwargs("easyocr", "gpu:0") == {"gpu": True}
    assert build_ocr_backend_kwargs("paddle", None) == {"device": "cpu"}
    assert build_ocr_backend_kwargs("paddle", "gpu") == {"device": "gpu:0"}
    assert build_ocr_backend_kwargs("paddle", "gpu:1") == {"device": "gpu:1"}


def test_create_ocr_backend_rejects_unknown_name() -> None:
    with pytest.raises(ValueError):
        create_ocr_backend("unknown")  # type: ignore[arg-type]


def test_paddle_backend_raises_clear_error_when_missing(monkeypatch) -> None:
    monkeypatch.delitem(sys.modules, "paddleocr", raising=False)
    original_import = builtins.__import__

    def failing_import(name, *args, **kwargs):
        if name == "paddleocr":
            raise ImportError("simulated missing paddleocr")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", failing_import)

    with pytest.raises(OCRBackendError):
        PaddleOCRBackend()


def test_easyocr_backend_raises_clear_error_when_missing(monkeypatch) -> None:
    monkeypatch.delitem(sys.modules, "easyocr", raising=False)
    original_import = builtins.__import__

    def failing_import(name, *args, **kwargs):
        if name == "easyocr":
            raise ImportError("simulated missing easyocr")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", failing_import)

    with pytest.raises(OCRBackendError):
        EasyOCRBackend()


def test_create_ocr_backend_with_preflight_runs_preflight_before_local_init(monkeypatch) -> None:
    preflight_calls: list[tuple[str, dict[str, object]]] = []

    monkeypatch.setattr(
        ocr_backends,
        "preflight_ocr_backend",
        lambda backend_name="easyocr", **kwargs: preflight_calls.append((backend_name, kwargs)),
    )
    monkeypatch.setattr(ocr_backends, "create_ocr_backend", lambda backend_name="easyocr", **kwargs: kwargs)

    backend = create_ocr_backend_with_preflight("easyocr", gpu=False)

    assert backend == {"gpu": False}
    assert preflight_calls == [("easyocr", {"timeout_sec": 60.0, "python_executable": None, "gpu": False})]


def test_create_ocr_backend_with_preflight_skips_windows_easyocr_gpu_preflight(monkeypatch) -> None:
    preflight_calls: list[tuple[str, dict[str, object]]] = []

    monkeypatch.setattr(ocr_backends.sys, "platform", "win32")
    monkeypatch.setattr(
        ocr_backends,
        "preflight_ocr_backend",
        lambda backend_name="easyocr", **kwargs: preflight_calls.append((backend_name, kwargs)),
    )
    monkeypatch.setattr(ocr_backends, "create_ocr_backend", lambda backend_name="easyocr", **kwargs: kwargs)

    backend = create_ocr_backend_with_preflight("easyocr", gpu=True)

    assert backend == {"gpu": True}
    assert preflight_calls == []


def test_preflight_ocr_backend_raises_clear_error_when_child_reports_exception(monkeypatch) -> None:
    payload = (
        "noise\n"
        '__OCR_PREFLIGHT__{"ok": false, "error_type": "OSError", "message": "shm.dll failed"}\n'
    )
    monkeypatch.setattr(
        ocr_backends.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 1, stdout=payload, stderr=""),
    )

    with pytest.raises(OCRBackendPreflightError, match="OSError: shm\\.dll failed"):
        preflight_ocr_backend("easyocr", gpu=False)


def test_preflight_ocr_backend_raises_clear_error_when_child_crashes(monkeypatch) -> None:
    monkeypatch.setattr(
        ocr_backends.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 3221225477, stdout="", stderr=""),
    )

    with pytest.raises(OCRBackendPreflightError, match="native access violation"):
        preflight_ocr_backend("easyocr", gpu=False)


def test_preflight_ocr_backend_raises_clear_error_on_timeout(monkeypatch) -> None:
    def fake_run(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=args[0], timeout=kwargs["timeout"])

    monkeypatch.setattr(ocr_backends.subprocess, "run", fake_run)

    with pytest.raises(OCRBackendPreflightError, match="timed out after 60.0s"):
        preflight_ocr_backend("easyocr", gpu=False)


def test_paddle_backend_translates_results(monkeypatch) -> None:
    captured_kwargs: dict[str, object] = {}

    class FakePaddleOCR:
        def __init__(self, **kwargs) -> None:
            captured_kwargs.update(kwargs)

        def predict(self, image, *, use_textline_orientation=None):
            del image, use_textline_orientation
            return [
                {
                    "res": {
                        "dt_polys": [
                            np.array([[1, 2], [11, 2], [11, 12], [1, 12]]),
                        ],
                        "rec_texts": ["COLD"],
                        "rec_scores": [0.95],
                    }
                }
            ]

    module = types.SimpleNamespace(PaddleOCR=FakePaddleOCR)
    monkeypatch.setitem(sys.modules, "paddleocr", module)

    backend = PaddleOCRBackend(device="gpu:0")
    detections = backend.detect_text(np.zeros((20, 20, 3), dtype=np.uint8))

    assert len(detections) == 1
    assert detections[0].text == "COLD"
    assert detections[0].confidence == 0.95
    assert captured_kwargs["device"] == "gpu:0"


def test_easyocr_backend_translates_results(monkeypatch) -> None:
    class FakeReader:
        last_kwargs: dict[str, object] | None = None

        def __init__(self, languages, gpu=False) -> None:
            self.languages = languages
            self.gpu = gpu

        def readtext(self, image, detail=1, allowlist=None, contrast_ths=None, text_threshold=None, low_text=None):
            del image, detail
            type(self).last_kwargs = {
                "allowlist": allowlist,
                "contrast_ths": contrast_ths,
                "text_threshold": text_threshold,
                "low_text": low_text,
            }
            return [
                (
                    [[1, 2], [11, 2], [11, 12], [1, 12]],
                    "JAX",
                    0.91,
                )
            ]

    module = types.SimpleNamespace(Reader=FakeReader)
    monkeypatch.setitem(sys.modules, "easyocr", module)

    backend = EasyOCRBackend()
    detections = backend.detect_text(np.zeros((20, 20, 3), dtype=np.uint8))

    assert len(detections) == 1
    assert detections[0].text == "JAX"
    assert detections[0].confidence == 0.91


def test_easyocr_backend_routes_hint_specific_readtext_kwargs(monkeypatch) -> None:
    class FakeReader:
        last_kwargs: dict[str, object] | None = None

        def __init__(self, languages, gpu=False) -> None:
            self.languages = languages
            self.gpu = gpu

        def readtext(self, image, detail=1, allowlist=None, contrast_ths=None, text_threshold=None, low_text=None):
            del image, detail
            type(self).last_kwargs = {
                "allowlist": allowlist,
                "contrast_ths": contrast_ths,
                "text_threshold": text_threshold,
                "low_text": low_text,
            }
            return [
                (
                    [[1, 2], [11, 2], [11, 12], [1, 12]],
                    "2",
                    0.93,
                )
            ]

    module = types.SimpleNamespace(Reader=FakeReader)
    monkeypatch.setitem(sys.modules, "easyocr", module)

    backend = EasyOCRBackend()
    backend.detect_text(np.zeros((20, 20, 3), dtype=np.uint8), hint="center_clue_count")

    assert FakeReader.last_kwargs is not None
    assert FakeReader.last_kwargs["allowlist"] == "0123456789INF∞IL|"
    assert FakeReader.last_kwargs["contrast_ths"] == 0.05


def test_paddle_backend_legacy_ocr_path_ignores_hint_and_translates_results(monkeypatch) -> None:
    captured_kwargs: dict[str, object] = {}

    class FakePaddleOCR:
        def __init__(self, **kwargs) -> None:
            captured_kwargs.update(kwargs)

        def ocr(self, image, cls=False):
            del image, cls
            return [
                [
                    (
                        [[1, 2], [11, 2], [11, 12], [1, 12]],
                        ("COLD", 0.95),
                    )
                ]
            ]

    module = types.SimpleNamespace(PaddleOCR=FakePaddleOCR)
    monkeypatch.setitem(sys.modules, "paddleocr", module)

    backend = PaddleOCRBackend(device="cpu")
    detections = backend.detect_text(np.zeros((20, 20, 3), dtype=np.uint8), hint="center_clue_banner")

    assert len(detections) == 1
    assert detections[0].text == "COLD"
    assert detections[0].confidence == 0.95
    assert captured_kwargs["device"] == "cpu"
