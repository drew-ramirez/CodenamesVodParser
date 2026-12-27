from __future__ import annotations

import io
import shutil
from pathlib import Path

import pytest
from PIL import Image

from app.infra.vod_source import CachedVodSectionStore, VodSource, VodSourceError


def _jpeg_bytes(color: tuple[int, int, int]) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (2, 1), color=color).save(buffer, format="JPEG")
    return buffer.getvalue()


class FakeWritable(io.BytesIO):
    def __init__(self) -> None:
        super().__init__()
        self.written = b""

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.written = self.getvalue()
        super().close()


class FakeProcess:
    def __init__(self, command: list[str], stdout_bytes: bytes, *, returncode: int = 0) -> None:
        self.command = command
        self.stdin = FakeWritable()
        self.stdout = io.BytesIO(stdout_bytes)
        self.stderr = io.BytesIO()
        self.returncode = returncode
        self.killed = False

    def communicate(self, timeout: float | None = None) -> tuple[bytes, bytes]:
        del timeout
        return self.stdout.getvalue(), self.stderr.getvalue()

    def kill(self) -> None:
        self.killed = True

    def poll(self) -> int | None:
        return self.returncode


class FakeReadable(io.BytesIO):
    pass


class FakeUrlStream:
    def __init__(self, url: str) -> None:
        self.url = url

    def open(self) -> io.BytesIO:
        raise AssertionError("open() should not be used when a direct URL is available")


class FakePipeStream:
    def __init__(self, payload: bytes) -> None:
        self.handle = FakeReadable(payload)

    def open(self) -> FakeReadable:
        return self.handle


class FakeSession:
    def __init__(self, stream: object) -> None:
        self.stream = stream
        self.requested_urls: list[str] = []

    def streams(self, vod_url: str) -> dict[str, object]:
        self.requested_urls.append(vod_url)
        return {"best": self.stream}


def test_iter_window_frames_uses_stream_url_when_available() -> None:
    frames_blob = _jpeg_bytes((255, 0, 0)) + _jpeg_bytes((0, 255, 0))
    processes: list[FakeProcess] = []

    def popen_factory(command: list[str], **kwargs) -> FakeProcess:
        del kwargs
        process = FakeProcess(command, frames_blob)
        process.stdin = None  # type: ignore[assignment]
        processes.append(process)
        return process

    source = VodSource(
        ffmpeg_path="ffmpeg-test",
        stream_session_factory=lambda: FakeSession(FakeUrlStream("https://media.example/vod.m3u8")),
        popen_factory=popen_factory,
    )

    frames = list(
        source.iter_window_frames(
            "https://twitch.tv/videos/1",
            start_sec=10.0,
            duration_sec=1.0,
            fps=2.0,
        )
    )

    assert len(frames) == 2
    assert frames[0].frame_index_in_window == 0
    assert frames[1].timestamp_sec == pytest.approx(10.5)
    assert frames[0].frame_bgr.shape == (1, 2, 3)
    assert "https://media.example/vod.m3u8" in processes[0].command


def test_iter_window_frames_adds_hwaccel_for_seekable_inputs() -> None:
    frames_blob = _jpeg_bytes((255, 0, 0))
    processes: list[FakeProcess] = []

    def popen_factory(command: list[str], **kwargs) -> FakeProcess:
        del kwargs
        process = FakeProcess(command, frames_blob)
        process.stdin = None  # type: ignore[assignment]
        processes.append(process)
        return process

    source = VodSource(
        ffmpeg_path="ffmpeg-test",
        ffmpeg_hwaccel="cuda",
        stream_session_factory=lambda: FakeSession(FakeUrlStream("https://media.example/vod.m3u8")),
        popen_factory=popen_factory,
    )

    frames = list(
        source.iter_window_frames(
            "https://twitch.tv/videos/1",
            start_sec=10.0,
            duration_sec=1.0,
            fps=1.0,
        )
    )

    assert len(frames) == 1
    assert processes[0].command[:6] == [
        "ffmpeg-test",
        "-hide_banner",
        "-loglevel",
        "error",
        "-hwaccel",
        "cuda",
    ]


def test_iter_window_frames_falls_back_to_pipe_input() -> None:
    frames_blob = _jpeg_bytes((10, 20, 30))
    stream = FakePipeStream(b"stream-bytes")
    process_holder: dict[str, FakeProcess] = {}

    def popen_factory(command: list[str], **kwargs) -> FakeProcess:
        del kwargs
        process = FakeProcess(command, frames_blob)
        process_holder["process"] = process
        return process

    source = VodSource(
        ffmpeg_path="ffmpeg-test",
        stream_session_factory=lambda: FakeSession(stream),
        popen_factory=popen_factory,
    )

    frames = list(
        source.iter_window_frames(
            "https://twitch.tv/videos/2",
            start_sec=5.0,
            duration_sec=1.0,
            fps=1.0,
        )
    )

    assert len(frames) == 1
    assert process_holder["process"].stdin.written == b"stream-bytes"
    assert process_holder["process"].stdin.closed
    assert stream.handle.closed
    assert "pipe:0" in process_holder["process"].command


def test_iter_window_frames_does_not_use_hwaccel_for_pipe_input() -> None:
    frames_blob = _jpeg_bytes((10, 20, 30))
    stream = FakePipeStream(b"stream-bytes")
    process_holder: dict[str, FakeProcess] = {}

    def popen_factory(command: list[str], **kwargs) -> FakeProcess:
        del kwargs
        process = FakeProcess(command, frames_blob)
        process_holder["process"] = process
        return process

    source = VodSource(
        ffmpeg_path="ffmpeg-test",
        ffmpeg_hwaccel="cuda",
        stream_session_factory=lambda: FakeSession(stream),
        popen_factory=popen_factory,
    )

    frames = list(
        source.iter_window_frames(
            "https://twitch.tv/videos/2",
            start_sec=5.0,
            duration_sec=1.0,
            fps=1.0,
        )
    )

    assert len(frames) == 1
    assert "-hwaccel" not in process_holder["process"].command


def test_iter_window_frames_falls_back_to_software_decode_after_hwaccel_failure() -> None:
    frames_blob = _jpeg_bytes((255, 0, 0))
    processes: list[FakeProcess] = []

    def popen_factory(command: list[str], **kwargs) -> FakeProcess:
        del kwargs
        returncode = 1 if "-hwaccel" in command else 0
        process = FakeProcess(command, frames_blob, returncode=returncode)
        process.stdin = None  # type: ignore[assignment]
        if returncode:
            process.stderr = io.BytesIO(b"hw decode failed")
        processes.append(process)
        return process

    source = VodSource(
        ffmpeg_path="ffmpeg-test",
        ffmpeg_hwaccel="cuda",
        stream_session_factory=lambda: FakeSession(FakeUrlStream("https://media.example/vod.m3u8")),
        popen_factory=popen_factory,
    )

    frames = list(
        source.iter_window_frames(
            "https://twitch.tv/videos/1",
            start_sec=10.0,
            duration_sec=1.0,
            fps=1.0,
        )
    )

    assert len(frames) == 1
    assert len(processes) == 2
    assert "-hwaccel" in processes[0].command
    assert "-hwaccel" not in processes[1].command


def test_iter_window_frames_raises_on_ffmpeg_error() -> None:
    def popen_factory(command: list[str], **kwargs) -> FakeProcess:
        del kwargs
        process = FakeProcess(command, b"", returncode=1)
        process.stderr = io.BytesIO(b"bad ffmpeg run")
        return process

    source = VodSource(
        ffmpeg_path="ffmpeg-test",
        stream_session_factory=lambda: FakeSession(FakeUrlStream("https://media.example/vod.m3u8")),
        popen_factory=popen_factory,
    )

    with pytest.raises(VodSourceError, match="ffmpeg exited with status 1"):
        list(
            source.iter_window_frames(
                "https://twitch.tv/videos/3",
                start_sec=0.0,
                duration_sec=1.0,
                fps=1.0,
            )
        )


def test_export_frame_uses_seekable_input_with_hwaccel() -> None:
    processes: list[FakeProcess] = []

    def popen_factory(command: list[str], **kwargs) -> FakeProcess:
        del kwargs
        process = FakeProcess(command, b"")
        process.stdin = None  # type: ignore[assignment]
        processes.append(process)
        return process

    temp_dir = Path("build/test-temp/vod-source-export")
    temp_dir.mkdir(parents=True, exist_ok=True)
    source_file = temp_dir / "cached.ts"
    source_file.write_bytes(b"fake-transport-stream")
    output_path = temp_dir / "frame.png"

    source = VodSource(
        ffmpeg_path="ffmpeg-test",
        ffmpeg_hwaccel="cuda",
        popen_factory=popen_factory,
    )

    exported = source.export_frame(str(source_file), 12.5, output_path)

    assert exported == output_path
    assert processes[0].command == [
        "ffmpeg-test",
        "-hide_banner",
        "-loglevel",
        "error",
        "-hwaccel",
        "cuda",
        "-ss",
        "12.500",
        "-i",
        str(source_file),
        "-frames:v",
        "1",
        "-y",
        str(output_path),
    ]


def test_export_frame_retries_without_hwaccel_after_failure() -> None:
    processes: list[FakeProcess] = []

    def popen_factory(command: list[str], **kwargs) -> FakeProcess:
        del kwargs
        returncode = 1 if "-hwaccel" in command else 0
        process = FakeProcess(command, b"", returncode=returncode)
        process.stdin = None  # type: ignore[assignment]
        if returncode:
            process.stderr = io.BytesIO(b"hw export failed")
        processes.append(process)
        return process

    temp_dir = Path("build/test-temp/vod-source-export-fallback")
    temp_dir.mkdir(parents=True, exist_ok=True)
    source_file = temp_dir / "cached.ts"
    source_file.write_bytes(b"fake-transport-stream")
    output_path = temp_dir / "frame.jpg"

    source = VodSource(
        ffmpeg_path="ffmpeg-test",
        ffmpeg_hwaccel="cuda",
        popen_factory=popen_factory,
    )

    source.export_frame(str(source_file), 7.0, output_path, image_format="jpg", jpeg_quality=4)

    assert len(processes) == 2
    assert "-hwaccel" in processes[0].command
    assert "-hwaccel" not in processes[1].command
    assert ["-q:v", "4"] == processes[1].command[10:12]


def test_export_frame_requires_seekable_input_source() -> None:
    source = VodSource(
        ffmpeg_path="ffmpeg-test",
        stream_session_factory=lambda: FakeSession(FakePipeStream(b"stream-bytes")),
        popen_factory=lambda command, **kwargs: FakeProcess(command, b""),
    )

    with pytest.raises(VodSourceError, match="seekable input source"):
        source.export_frame("https://twitch.tv/videos/4", 1.0, "build/test-temp/frame.png")


def test_iter_window_frames_uses_cached_section_with_section_relative_seek() -> None:
    cache_dir = Path("build/test-temp/vod-cache-hit")
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    store = CachedVodSectionStore(cache_dir)
    partial_path, media_path, manifest_path, cache_key = store.paths_for_write(
        vod_url="https://twitch.tv/videos/5",
        quality="best",
        start_sec=10.0,
        duration_sec=2.0,
        padding_sec=0.0,
    )
    partial_path.write_bytes(b"cached-section")
    store.commit_write(
        partial_path=partial_path,
        media_path=media_path,
        manifest_path=manifest_path,
        cache_key=cache_key,
        vod_url="https://twitch.tv/videos/5",
        quality="best",
        start_sec=10.0,
        duration_sec=2.0,
        padding_sec=0.0,
    )
    frames_blob = _jpeg_bytes((255, 0, 0))
    processes: list[FakeProcess] = []

    def popen_factory(command: list[str], **kwargs) -> FakeProcess:
        del kwargs
        process = FakeProcess(command, frames_blob)
        process.stdin = None  # type: ignore[assignment]
        processes.append(process)
        return process

    source = VodSource(
        ffmpeg_path="ffmpeg-test",
        vod_cache_dir=cache_dir,
        cache_policy="read",
        popen_factory=popen_factory,
    )

    frames = list(source.iter_window_frames("https://twitch.tv/videos/5", 10.0, 2.0, 1.0))

    assert len(frames) == 1
    assert frames[0].timestamp_sec == pytest.approx(10.0)
    ss_index = processes[0].command.index("-ss")
    assert processes[0].command[ss_index : ss_index + 4] == ["-ss", "0.000", "-i", str(media_path)]


def test_cached_section_store_discards_orphan_partial() -> None:
    cache_dir = Path("build/test-temp/vod-cache-partial")
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    store = CachedVodSectionStore(cache_dir)
    partial_path, _, _, _ = store.paths_for_write(
        vod_url="https://twitch.tv/videos/6",
        quality="best",
        start_sec=10.0,
        duration_sec=2.0,
        padding_sec=0.0,
    )
    partial_path.write_bytes(b"incomplete")

    assert store.lookup(
        vod_url="https://twitch.tv/videos/6",
        quality="best",
        start_sec=10.0,
        duration_sec=2.0,
        padding_sec=0.0,
    ) is None
    assert not partial_path.exists()


def test_iter_window_frames_writes_cache_section_then_decodes_it() -> None:
    cache_dir = Path("build/test-temp/vod-cache-write")
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    frames_blob = _jpeg_bytes((0, 255, 0))
    processes: list[FakeProcess] = []

    def popen_factory(command: list[str], **kwargs) -> FakeProcess:
        del kwargs
        if "-c" in command and "copy" in command:
            Path(command[-1]).write_bytes(b"cached-section")
            process = FakeProcess(command, b"")
        else:
            process = FakeProcess(command, frames_blob)
        process.stdin = None  # type: ignore[assignment]
        processes.append(process)
        return process

    source = VodSource(
        ffmpeg_path="ffmpeg-test",
        stream_session_factory=lambda: FakeSession(FakeUrlStream("https://media.example/vod.m3u8")),
        vod_cache_dir=cache_dir,
        cache_policy="write",
        popen_factory=popen_factory,
    )

    frames = list(source.iter_window_frames("https://twitch.tv/videos/7", 20.0, 2.0, 1.0))

    assert len(frames) == 1
    assert len(processes) == 2
    assert "-c" in processes[0].command
    assert processes[0].command[-4:-2] == ["-f", "mpegts"]
    ss_index = processes[1].command.index("-ss")
    assert processes[1].command[ss_index : ss_index + 2] == ["-ss", "0.000"]
    assert list(cache_dir.glob("*.json"))
    assert not list(cache_dir.glob("*.partial"))
