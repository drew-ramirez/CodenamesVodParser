"""Bounded frame access for Twitch VODs using Streamlink and ffmpeg"""

from __future__ import annotations

import io
import json
import hashlib
import os
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Callable, Iterator, Mapping, Protocol

import numpy as np
from PIL import Image

from app.core.settings import get_settings

StreamSessionFactory = Callable[[], object]
PopenFactory = Callable[..., subprocess.Popen]


class VodSourceError(RuntimeError):
    """Raised when a VOD frame window cannot be decoded."""


class _RetryWithoutHardwareDecode(RuntimeError):
    """Raised internally when ffmpeg hardware decode should fall back to software."""


@dataclass(frozen=True)
class FrameSample:
    """A decoded frame from a requested VOD time window."""

    timestamp_sec: float
    frame_bgr: np.ndarray
    frame_index_in_window: int


class SupportsOpen(Protocol):
    """Protocol for Streamlink stream objects used by VodSource."""

    def open(self) -> BinaryIO:
        ...


@dataclass(frozen=True, slots=True)
class CachedVodSection:
    media_path: Path
    manifest_path: Path
    vod_url: str
    quality: str
    start_sec: float
    duration_sec: float
    padding_sec: float
    cache_format: str


class CachedVodSectionStore:
    """File-backed cache for seekable VOD sections."""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        max_age_sec: float | None = None,
        max_bytes: int | None = None,
        cache_format: str = "ts",
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.max_age_sec = max_age_sec
        self.max_bytes = max_bytes
        self.cache_format = cache_format.strip(".").lower() or "ts"

    def key(
        self,
        *,
        vod_url: str,
        quality: str,
        start_sec: float,
        duration_sec: float,
        padding_sec: float,
    ) -> str:
        payload = json.dumps(
            {
                "vod_url": self._normalize_vod_url(vod_url),
                "quality": quality,
                "start_sec": round(start_sec, 3),
                "duration_sec": round(duration_sec, 3),
                "padding_sec": round(padding_sec, 3),
                "cache_format": self.cache_format,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    def lookup(
        self,
        *,
        vod_url: str,
        quality: str,
        start_sec: float,
        duration_sec: float,
        padding_sec: float,
    ) -> CachedVodSection | None:
        cache_key = self.key(
            vod_url=vod_url,
            quality=quality,
            start_sec=start_sec,
            duration_sec=duration_sec,
            padding_sec=padding_sec,
        )
        manifest_path = self.cache_dir / f"{cache_key}.json"
        media_path = self.cache_dir / f"{cache_key}.{self.cache_format}"
        partial_path = self.cache_dir / f"{cache_key}.{self.cache_format}.partial"
        if partial_path.exists() and not manifest_path.exists():
            partial_path.unlink(missing_ok=True)
        if not manifest_path.exists() or not media_path.exists() or media_path.stat().st_size <= 0:
            return None
        if self.max_age_sec is not None and time.time() - manifest_path.stat().st_mtime > self.max_age_sec:
            return None
        if self.max_bytes is not None and media_path.stat().st_size > self.max_bytes:
            return None
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if payload.get("cache_key") != cache_key:
            return None
        return CachedVodSection(
            media_path=media_path,
            manifest_path=manifest_path,
            vod_url=str(payload.get("vod_url") or vod_url),
            quality=str(payload.get("quality") or quality),
            start_sec=float(payload.get("start_sec") or start_sec),
            duration_sec=float(payload.get("duration_sec") or duration_sec),
            padding_sec=float(payload.get("padding_sec") or padding_sec),
            cache_format=str(payload.get("cache_format") or self.cache_format),
        )

    def paths_for_write(
        self,
        *,
        vod_url: str,
        quality: str,
        start_sec: float,
        duration_sec: float,
        padding_sec: float,
    ) -> tuple[Path, Path, Path, str]:
        cache_key = self.key(
            vod_url=vod_url,
            quality=quality,
            start_sec=start_sec,
            duration_sec=duration_sec,
            padding_sec=padding_sec,
        )
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        return (
            self.cache_dir / f"{cache_key}.{self.cache_format}.partial",
            self.cache_dir / f"{cache_key}.{self.cache_format}",
            self.cache_dir / f"{cache_key}.json",
            cache_key,
        )

    def commit_write(
        self,
        *,
        partial_path: Path,
        media_path: Path,
        manifest_path: Path,
        cache_key: str,
        vod_url: str,
        quality: str,
        start_sec: float,
        duration_sec: float,
        padding_sec: float,
    ) -> CachedVodSection:
        if not partial_path.exists() or partial_path.stat().st_size <= 0:
            partial_path.unlink(missing_ok=True)
            raise VodSourceError("cached VOD section was empty")
        os.replace(partial_path, media_path)
        manifest_payload = {
            "cache_key": cache_key,
            "vod_url": self._normalize_vod_url(vod_url),
            "quality": quality,
            "start_sec": start_sec,
            "duration_sec": duration_sec,
            "padding_sec": padding_sec,
            "cache_format": self.cache_format,
            "size_bytes": media_path.stat().st_size,
            "created_at": time.time(),
        }
        partial_manifest_path = manifest_path.with_suffix(".json.partial")
        partial_manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
        os.replace(partial_manifest_path, manifest_path)
        return CachedVodSection(
            media_path=media_path,
            manifest_path=manifest_path,
            vod_url=manifest_payload["vod_url"],
            quality=quality,
            start_sec=start_sec,
            duration_sec=duration_sec,
            padding_sec=padding_sec,
            cache_format=self.cache_format,
        )

    @staticmethod
    def _normalize_vod_url(vod_url: str) -> str:
        return vod_url.strip()


def _default_stream_session_factory() -> object:
    from streamlink import Streamlink

    return Streamlink()


class VodSource:
    """Decode bounded frame windows from Twitch VOD streams."""

    def __init__(
        self,
        *,
        ffmpeg_path: str | None = None,
        ffmpeg_hwaccel: str | None = None,
        stream_quality: str = "best",
        stream_session_factory: StreamSessionFactory | None = None,
        popen_factory: PopenFactory = subprocess.Popen,
        chunk_size: int = 64 * 1024,
        process_timeout_sec: float = 60.0,
        vod_cache_dir: str | Path | None = None,
        cache_policy: str = "off",
        cache_max_age_sec: float | None = None,
        cache_max_bytes: int | None = None,
        cache_padding_sec: float = 0.0,
        cache_format: str = "ts",
    ) -> None:
        settings = get_settings()
        self.ffmpeg_path = ffmpeg_path or settings.ffmpeg_path
        self.ffmpeg_hwaccel = ffmpeg_hwaccel if ffmpeg_hwaccel is not None else settings.ffmpeg_hwaccel
        self.stream_quality = stream_quality
        self.stream_session_factory = stream_session_factory or _default_stream_session_factory
        self.popen_factory = popen_factory
        self.chunk_size = chunk_size
        self.process_timeout_sec = process_timeout_sec
        if cache_policy not in {"off", "read", "write", "refresh"}:
            raise ValueError("cache_policy must be one of: off, read, write, refresh")
        if cache_padding_sec < 0:
            raise ValueError("cache_padding_sec must be >= 0")
        self.cache_policy = cache_policy
        self.cache_padding_sec = cache_padding_sec
        self.cache_store = (
            CachedVodSectionStore(
                vod_cache_dir,
                max_age_sec=cache_max_age_sec,
                max_bytes=cache_max_bytes,
                cache_format=cache_format,
            )
            if vod_cache_dir is not None and cache_policy != "off"
            else None
        )

    def iter_window_frames(
        self,
        vod_url: str,
        start_sec: float,
        duration_sec: float,
        fps: float,
    ) -> Iterator[FrameSample]:
        """Yield decoded BGR frames for a bounded VOD window."""

        if start_sec < 0:
            raise ValueError("start_sec must be >= 0")
        if duration_sec <= 0:
            raise ValueError("duration_sec must be > 0")
        if fps <= 0:
            raise ValueError("fps must be > 0")

        cached_section = self._lookup_cached_section(vod_url, start_sec, duration_sec)
        if cached_section is not None:
            yield from self._iter_frames_from_input_source(
                input_source=str(cached_section.media_path),
                start_sec=self.cache_padding_sec,
                duration_sec=duration_sec,
                fps=fps,
                use_seekable_input=True,
                output_timestamp_base=start_sec,
            )
            return

        if self.cache_store is not None and self.cache_policy in {"write", "refresh"}:
            cached_section = self._write_cached_section(vod_url, start_sec, duration_sec)
            yield from self._iter_frames_from_input_source(
                input_source=str(cached_section.media_path),
                start_sec=self.cache_padding_sec,
                duration_sec=duration_sec,
                fps=fps,
                use_seekable_input=True,
                output_timestamp_base=start_sec,
            )
            return

        input_source, use_seekable_input, stream = self._resolve_input_source(vod_url)
        if input_source is not None and Path(vod_url).exists():
            yield from self._iter_frames_from_input_source(
                input_source=input_source,
                start_sec=start_sec,
                duration_sec=duration_sec,
                fps=fps,
                use_seekable_input=use_seekable_input,
                output_timestamp_base=start_sec,
            )
            return

        yield from self._iter_frames_from_input_source(
            input_source=input_source,
            start_sec=start_sec,
            duration_sec=duration_sec,
            fps=fps,
            use_seekable_input=use_seekable_input,
            stream=stream,
            output_timestamp_base=start_sec,
        )

    def export_frame(
        self,
        vod_url: str,
        timestamp_sec: float,
        output_path: str | Path,
        *,
        image_format: str = "png",
        jpeg_quality: int = 2,
    ) -> Path:
        """Export one high-quality still frame from a seekable VOD source."""

        if timestamp_sec < 0:
            raise ValueError("timestamp_sec must be >= 0")
        normalized_format = image_format.strip().lower()
        if normalized_format not in {"png", "jpg", "jpeg"}:
            raise ValueError("image_format must be one of: png, jpg, jpeg")
        if not 1 <= jpeg_quality <= 31:
            raise ValueError("jpeg_quality must be between 1 and 31")

        input_source, use_seekable_input, stream = self._resolve_input_source(vod_url)
        if not use_seekable_input or input_source is None or stream is not None:
            raise VodSourceError("Frame export requires a seekable input source; cache the VOD locally first")

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        enable_hwaccel = self._should_use_hardware_decode(
            input_source=input_source,
            use_seekable_input=use_seekable_input,
        )
        try:
            self._run_ffmpeg_export(
                input_source=input_source,
                timestamp_sec=timestamp_sec,
                output_path=output_file,
                image_format=normalized_format,
                jpeg_quality=jpeg_quality,
                enable_hwaccel=enable_hwaccel,
            )
        except _RetryWithoutHardwareDecode:
            self._run_ffmpeg_export(
                input_source=input_source,
                timestamp_sec=timestamp_sec,
                output_path=output_file,
                image_format=normalized_format,
                jpeg_quality=jpeg_quality,
                enable_hwaccel=False,
            )
        return output_file

    def _iter_frames_from_input_source(
        self,
        *,
        input_source: str | None,
        start_sec: float,
        duration_sec: float,
        fps: float,
        use_seekable_input: bool,
        stream: SupportsOpen | None = None,
        output_timestamp_base: float | None = None,
    ) -> Iterator[FrameSample]:
        enable_hwaccel = self._should_use_hardware_decode(
            input_source=input_source,
            use_seekable_input=use_seekable_input,
        )
        try:
            stdout_data = self._decode_window_to_bytes(
                input_source=input_source,
                start_sec=start_sec,
                duration_sec=duration_sec,
                fps=fps,
                use_seekable_input=use_seekable_input,
                stream=stream,
                enable_hwaccel=enable_hwaccel,
            )
        except _RetryWithoutHardwareDecode:
            stdout_data = self._decode_window_to_bytes(
                input_source=input_source,
                start_sec=start_sec,
                duration_sec=duration_sec,
                fps=fps,
                use_seekable_input=use_seekable_input,
                stream=stream,
                enable_hwaccel=False,
            )

        for index, frame_bytes in enumerate(self._extract_jpeg_frames(stdout_data)):
            frame_rgb = Image.open(io.BytesIO(frame_bytes)).convert("RGB")
            frame_bgr = np.asarray(frame_rgb)[:, :, ::-1].copy()
            yield FrameSample(
                timestamp_sec=(start_sec if output_timestamp_base is None else output_timestamp_base) + (index / fps),
                frame_bgr=frame_bgr,
                frame_index_in_window=index,
            )

    def _lookup_cached_section(
        self,
        vod_url: str,
        start_sec: float,
        duration_sec: float,
    ) -> CachedVodSection | None:
        if self.cache_store is None or self.cache_policy not in {"read", "write"}:
            return None
        return self.cache_store.lookup(
            vod_url=vod_url,
            quality=self.stream_quality,
            start_sec=start_sec,
            duration_sec=duration_sec,
            padding_sec=self.cache_padding_sec,
        )

    def _write_cached_section(
        self,
        vod_url: str,
        start_sec: float,
        duration_sec: float,
    ) -> CachedVodSection:
        if self.cache_store is None:
            raise VodSourceError("VOD cache store is not configured")
        partial_path, media_path, manifest_path, cache_key = self.cache_store.paths_for_write(
            vod_url=vod_url,
            quality=self.stream_quality,
            start_sec=start_sec,
            duration_sec=duration_sec,
            padding_sec=self.cache_padding_sec,
        )
        partial_path.unlink(missing_ok=True)
        cache_start_sec = max(0.0, start_sec - self.cache_padding_sec)
        cache_duration_sec = duration_sec + (start_sec - cache_start_sec) + self.cache_padding_sec
        input_source, use_seekable_input, stream = self._resolve_input_source(vod_url)
        self._run_ffmpeg_section_cache(
            input_source=input_source,
            stream=stream,
            start_sec=cache_start_sec,
            duration_sec=cache_duration_sec,
            use_seekable_input=use_seekable_input,
            output_path=partial_path,
        )
        return self.cache_store.commit_write(
            partial_path=partial_path,
            media_path=media_path,
            manifest_path=manifest_path,
            cache_key=cache_key,
            vod_url=vod_url,
            quality=self.stream_quality,
            start_sec=start_sec,
            duration_sec=duration_sec,
            padding_sec=self.cache_padding_sec,
        )

    def _decode_window_to_bytes(
        self,
        *,
        input_source: str | None,
        start_sec: float,
        duration_sec: float,
        fps: float,
        use_seekable_input: bool,
        stream: SupportsOpen | None,
        enable_hwaccel: bool,
    ) -> bytes:
        stream_handle: BinaryIO | None = None
        feed_thread: threading.Thread | None = None

        command = self._build_ffmpeg_command(
            input_source="pipe:0" if input_source is None else input_source,
            start_sec=start_sec,
            duration_sec=duration_sec,
            fps=fps,
            use_seekable_input=use_seekable_input,
            enable_hwaccel=enable_hwaccel,
        )

        process = self.popen_factory(
            command,
            stdin=subprocess.PIPE if input_source is None else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        try:
            if input_source is None:
                if stream is None:
                    raise VodSourceError("A stream handle is required for non-seekable input")
                stream_handle = self._open_stream(stream)
                stdin_handle = process.stdin
                if stdin_handle is None:
                    raise VodSourceError("ffmpeg stdin pipe is unavailable")
                feed_thread = threading.Thread(
                    target=self._feed_stream,
                    args=(stream_handle, stdin_handle),
                    daemon=True,
                )
                feed_thread.start()

            stdout_data, stderr_data = process.communicate(timeout=self.process_timeout_sec)

            if feed_thread is not None:
                feed_thread.join(timeout=self.process_timeout_sec)

            if process.returncode not in (0, None):
                stderr_text = stderr_data.decode("utf-8", errors="replace")
                if enable_hwaccel:
                    raise _RetryWithoutHardwareDecode(stderr_text)
                raise VodSourceError(
                    f"ffmpeg exited with status {process.returncode}: {stderr_text}"
                )
            return stdout_data
        except subprocess.TimeoutExpired as exc:
            process.kill()
            raise VodSourceError("ffmpeg window decode timed out") from exc
        finally:
            if stream_handle is not None and not stream_handle.closed:
                stream_handle.close()
            if process.stdout is not None and not process.stdout.closed:
                process.stdout.close()
            if process.stderr is not None and not process.stderr.closed:
                process.stderr.close()
            if process.stdin is not None and not process.stdin.closed:
                process.stdin.close()
            if process.poll() is None:
                process.kill()

    def _build_ffmpeg_command(
        self,
        *,
        input_source: str,
        start_sec: float,
        duration_sec: float,
        fps: float,
        use_seekable_input: bool,
        enable_hwaccel: bool,
    ) -> list[str]:
        base_command = [self.ffmpeg_path, "-hide_banner", "-loglevel", "error"]
        if enable_hwaccel and self.ffmpeg_hwaccel is not None:
            base_command.extend(["-hwaccel", self.ffmpeg_hwaccel])
        if use_seekable_input:
            base_command.extend(["-ss", f"{start_sec:.3f}"])
        base_command.extend(["-i", input_source])
        if not use_seekable_input:
            base_command.extend(["-ss", f"{start_sec:.3f}"])
        base_command.extend(
            [
                "-t",
                f"{duration_sec:.3f}",
                "-vf",
                f"fps={fps}",
                "-f",
                "image2pipe",
                "-vcodec",
                "mjpeg",
                "pipe:1",
            ]
        )
        return base_command

    def _build_ffmpeg_export_command(
        self,
        *,
        input_source: str,
        timestamp_sec: float,
        output_path: Path,
        image_format: str,
        jpeg_quality: int,
        enable_hwaccel: bool,
    ) -> list[str]:
        base_command = [self.ffmpeg_path, "-hide_banner", "-loglevel", "error"]
        if enable_hwaccel and self.ffmpeg_hwaccel is not None:
            base_command.extend(["-hwaccel", self.ffmpeg_hwaccel])
        base_command.extend(
            [
                "-ss",
                f"{timestamp_sec:.3f}",
                "-i",
                input_source,
                "-frames:v",
                "1",
            ]
        )
        if image_format in {"jpg", "jpeg"}:
            base_command.extend(["-q:v", str(jpeg_quality)])
        base_command.extend(["-y", str(output_path)])
        return base_command

    def _build_ffmpeg_section_cache_command(
        self,
        *,
        input_source: str,
        start_sec: float,
        duration_sec: float,
        output_path: Path,
        use_seekable_input: bool,
    ) -> list[str]:
        base_command = [self.ffmpeg_path, "-hide_banner", "-loglevel", "error"]
        if use_seekable_input:
            base_command.extend(["-ss", f"{start_sec:.3f}"])
        base_command.extend(["-i", input_source])
        if not use_seekable_input:
            base_command.extend(["-ss", f"{start_sec:.3f}"])
        base_command.extend(
            [
                "-t",
                f"{duration_sec:.3f}",
                "-c",
                "copy",
            ]
        )
        if ".ts" in output_path.suffixes:
            base_command.extend(["-f", "mpegts"])
        base_command.extend(["-y", str(output_path)])
        return base_command

    def _resolve_input_source(
        self,
        vod_url: str,
    ) -> tuple[str | None, bool, SupportsOpen | None]:
        local_path = Path(vod_url)
        if local_path.exists():
            return (str(local_path), True, None)

        session = self.stream_session_factory()
        available_streams = self._get_streams(session, vod_url)
        stream = available_streams.get(self.stream_quality)
        if stream is None:
            raise VodSourceError(
                f"Requested stream quality {self.stream_quality!r} is not available for {vod_url!r}"
            )

        input_source = getattr(stream, "url", None)
        if input_source is not None:
            return (str(input_source), True, None)
        return (None, False, stream)

    def _run_ffmpeg_export(
        self,
        *,
        input_source: str,
        timestamp_sec: float,
        output_path: Path,
        image_format: str,
        jpeg_quality: int,
        enable_hwaccel: bool,
    ) -> None:
        command = self._build_ffmpeg_export_command(
            input_source=input_source,
            timestamp_sec=timestamp_sec,
            output_path=output_path,
            image_format=image_format,
            jpeg_quality=jpeg_quality,
            enable_hwaccel=enable_hwaccel,
        )
        process = self.popen_factory(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            _, stderr_data = process.communicate(timeout=self.process_timeout_sec)
            if process.returncode not in (0, None):
                stderr_text = stderr_data.decode("utf-8", errors="replace")
                if enable_hwaccel:
                    raise _RetryWithoutHardwareDecode(stderr_text)
                raise VodSourceError(
                    f"ffmpeg exited with status {process.returncode}: {stderr_text}"
                )
        except subprocess.TimeoutExpired as exc:
            process.kill()
            raise VodSourceError("ffmpeg frame export timed out") from exc
        finally:
            if process.stdout is not None and not process.stdout.closed:
                process.stdout.close()
            if process.stderr is not None and not process.stderr.closed:
                process.stderr.close()
            if process.poll() is None:
                process.kill()

    def _run_ffmpeg_section_cache(
        self,
        *,
        input_source: str | None,
        stream: SupportsOpen | None,
        start_sec: float,
        duration_sec: float,
        use_seekable_input: bool,
        output_path: Path,
    ) -> None:
        stream_handle: BinaryIO | None = None
        feed_thread: threading.Thread | None = None
        command = self._build_ffmpeg_section_cache_command(
            input_source="pipe:0" if input_source is None else input_source,
            start_sec=start_sec,
            duration_sec=duration_sec,
            output_path=output_path,
            use_seekable_input=use_seekable_input,
        )
        process = self.popen_factory(
            command,
            stdin=subprocess.PIPE if input_source is None else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            if input_source is None:
                if stream is None:
                    raise VodSourceError("A stream handle is required for non-seekable input")
                stream_handle = self._open_stream(stream)
                if process.stdin is None:
                    raise VodSourceError("ffmpeg stdin pipe is unavailable")
                feed_thread = threading.Thread(
                    target=self._feed_stream,
                    args=(stream_handle, process.stdin),
                    daemon=True,
                )
                feed_thread.start()
            _, stderr_data = process.communicate(timeout=self.process_timeout_sec)
            if feed_thread is not None:
                feed_thread.join(timeout=self.process_timeout_sec)
            if process.returncode not in (0, None):
                stderr_text = stderr_data.decode("utf-8", errors="replace")
                raise VodSourceError(f"ffmpeg exited with status {process.returncode}: {stderr_text}")
        except subprocess.TimeoutExpired as exc:
            process.kill()
            raise VodSourceError("ffmpeg section cache timed out") from exc
        finally:
            if stream_handle is not None and not stream_handle.closed:
                stream_handle.close()
            if process.stdout is not None and not process.stdout.closed:
                process.stdout.close()
            if process.stderr is not None and not process.stderr.closed:
                process.stderr.close()
            if process.stdin is not None and not process.stdin.closed:
                process.stdin.close()
            if process.poll() is None:
                process.kill()

    def _should_use_hardware_decode(
        self,
        *,
        input_source: str | None,
        use_seekable_input: bool,
    ) -> bool:
        return bool(self.ffmpeg_hwaccel) and use_seekable_input and input_source is not None

    def _get_streams(self, session: object, vod_url: str) -> Mapping[str, SupportsOpen]:
        streams = getattr(session, "streams")(vod_url)
        if not isinstance(streams, Mapping):
            raise VodSourceError("Streamlink did not return a stream mapping")
        return streams

    def _open_stream(self, stream: SupportsOpen) -> BinaryIO:
        stream_handle = stream.open()
        if not hasattr(stream_handle, "read"):
            raise VodSourceError("Streamlink stream handle is not readable")
        return stream_handle

    def _feed_stream(self, stream_handle: BinaryIO, ffmpeg_stdin: BinaryIO) -> None:
        try:
            while True:
                chunk = stream_handle.read(self.chunk_size)
                if not chunk:
                    break
                ffmpeg_stdin.write(chunk)
                ffmpeg_stdin.flush()
        finally:
            if not ffmpeg_stdin.closed:
                ffmpeg_stdin.close()

    @staticmethod
    def _extract_jpeg_frames(buffer: bytes) -> Iterator[bytes]:
        start_marker = b"\xff\xd8"
        end_marker = b"\xff\xd9"
        scan_offset = 0

        while True:
            frame_start = buffer.find(start_marker, scan_offset)
            if frame_start == -1:
                return
            frame_end = buffer.find(end_marker, frame_start + 2)
            if frame_end == -1:
                return

            yield buffer[frame_start : frame_end + 2]
            scan_offset = frame_end + 2
