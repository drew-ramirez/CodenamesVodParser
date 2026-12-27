"""Create sparse VOD contact sheets for visual game/window bracketing."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.infra.roi_config import crop_roi, load_roi_config
from app.infra.vod_source import VodSource


@dataclass(frozen=True, slots=True)
class SavedSample:
    timestamp_sec: float
    full_frame_path: Path
    board_frame_path: Path | None


def _parse_time_offset(value: str) -> float:
    stripped = value.strip()
    if ":" not in stripped:
        return float(stripped)
    parts = stripped.split(":")
    if len(parts) != 3:
        raise ValueError("Timestamp must be raw seconds or HH:MM:SS")
    hours, minutes, seconds = parts
    return (int(hours) * 3600) + (int(minutes) * 60) + float(seconds)


def _format_timestamp(timestamp_sec: float) -> str:
    total_seconds = int(round(timestamp_sec))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _bgr_to_image(frame_bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(frame_bgr[:, :, ::-1]).convert("RGB")


def _image_to_bgr(image_path: Path) -> np.ndarray:
    frame_rgb = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
    return frame_rgb[:, :, ::-1].copy()


def _thumbnail_with_label(image_path: Path, *, label: str, tile_width: int, tile_height: int) -> Image.Image:
    image = Image.open(image_path).convert("RGB")
    label_height = 28
    image.thumbnail((tile_width, tile_height - label_height), Image.Resampling.LANCZOS)
    tile = Image.new("RGB", (tile_width, tile_height), (24, 24, 24))
    x = (tile_width - image.width) // 2
    y = label_height + ((tile_height - label_height - image.height) // 2)
    tile.paste(image, (x, y))

    draw = ImageDraw.Draw(tile)
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    draw.rectangle((0, 0, tile_width, label_height), fill=(10, 10, 10))
    draw.text((8, 6), label, fill=(245, 245, 245), font=font)
    return tile


def _write_contact_sheets(
    samples: list[SavedSample],
    *,
    output_dir: Path,
    image_kind: Literal["full", "board"],
    columns: int,
    tile_width: int,
    tile_height: int,
    page_size: int,
) -> list[Path]:
    sheet_paths: list[Path] = []
    usable_samples = [
        sample
        for sample in samples
        if image_kind == "full" or sample.board_frame_path is not None
    ]
    if not usable_samples:
        return sheet_paths

    for page_index in range(math.ceil(len(usable_samples) / page_size)):
        page_samples = usable_samples[page_index * page_size : (page_index + 1) * page_size]
        rows = math.ceil(len(page_samples) / columns)
        sheet = Image.new("RGB", (columns * tile_width, rows * tile_height), (18, 18, 18))
        for index, sample in enumerate(page_samples):
            image_path = sample.full_frame_path if image_kind == "full" else sample.board_frame_path
            if image_path is None:
                continue
            tile = _thumbnail_with_label(
                image_path,
                label=_format_timestamp(sample.timestamp_sec),
                tile_width=tile_width,
                tile_height=tile_height,
            )
            col = index % columns
            row = index // columns
            sheet.paste(tile, (col * tile_width, row * tile_height))
        sheet_path = output_dir / f"contact-sheet-{image_kind}-{page_index:02d}.jpg"
        sheet.save(sheet_path, quality=90)
        sheet_paths.append(sheet_path)
    return sheet_paths


def create_contact_sheet(
    *,
    vod_url: str,
    start_sec: float,
    duration_sec: float,
    sample_interval_sec: float,
    output_dir: Path,
    roi_config_path: Path | None,
    ffmpeg_path: str,
    process_timeout_sec: float,
    stream_quality: str,
    vod_cache_dir: str | None,
    cache_policy: str,
    crop_mode: Literal["full", "board", "both"],
    sampling_mode: Literal["export", "decode"],
    columns: int,
    tile_width: int,
    tile_height: int,
    page_size: int,
) -> dict[str, object]:
    if sample_interval_sec <= 0:
        raise ValueError("sample interval must be > 0")
    output_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = output_dir / "frames"
    board_dir = output_dir / "board"
    frames_dir.mkdir(parents=True, exist_ok=True)
    if crop_mode in {"board", "both"}:
        board_dir.mkdir(parents=True, exist_ok=True)

    roi_config = load_roi_config(roi_config_path) if roi_config_path is not None else None
    if crop_mode in {"board", "both"} and roi_config is None:
        raise ValueError("--roi-config is required when saving board crops")

    vod_source = VodSource(
        ffmpeg_path=ffmpeg_path,
        process_timeout_sec=process_timeout_sec,
        stream_quality=stream_quality,
        vod_cache_dir=vod_cache_dir,
        cache_policy=cache_policy,
    )

    samples: list[SavedSample] = []
    if sampling_mode == "export":
        sample_count = int(math.floor(duration_sec / sample_interval_sec)) + 1
        for index in range(sample_count):
            timestamp_sec = start_sec + (index * sample_interval_sec)
            if timestamp_sec > start_sec + duration_sec:
                break
            timestamp_label = f"{timestamp_sec:010.3f}"
            full_path = frames_dir / f"frame-{timestamp_label}.jpg"
            vod_source.export_frame(vod_url, timestamp_sec, full_path, image_format="jpg", jpeg_quality=2)

            board_path = None
            if crop_mode in {"board", "both"} and roi_config is not None:
                frame_bgr = _image_to_bgr(full_path)
                board_crop = crop_roi(frame_bgr, roi_config.require("board_region"))
                board_path = board_dir / f"board-{timestamp_label}.jpg"
                _bgr_to_image(board_crop).save(board_path, quality=92)

            samples.append(
                SavedSample(
                    timestamp_sec=timestamp_sec,
                    full_frame_path=full_path,
                    board_frame_path=board_path,
                )
            )
    else:
        fps = 1.0 / sample_interval_sec
        for sample in vod_source.iter_window_frames(vod_url, start_sec, duration_sec, fps):
            timestamp_label = f"{sample.timestamp_sec:010.3f}"
            full_path = frames_dir / f"frame-{timestamp_label}.jpg"
            full_image = _bgr_to_image(sample.frame_bgr)
            full_image.save(full_path, quality=88)

            board_path = None
            if crop_mode in {"board", "both"} and roi_config is not None:
                board_crop = crop_roi(sample.frame_bgr, roi_config.require("board_region"))
                board_path = board_dir / f"board-{timestamp_label}.jpg"
                _bgr_to_image(board_crop).save(board_path, quality=92)

            samples.append(
                SavedSample(
                    timestamp_sec=sample.timestamp_sec,
                    full_frame_path=full_path,
                    board_frame_path=board_path,
                )
            )

    sheet_paths: list[Path] = []
    if crop_mode in {"full", "both"}:
        sheet_paths.extend(
            _write_contact_sheets(
                samples,
                output_dir=output_dir,
                image_kind="full",
                columns=columns,
                tile_width=tile_width,
                tile_height=tile_height,
                page_size=page_size,
            )
        )
    if crop_mode in {"board", "both"}:
        sheet_paths.extend(
            _write_contact_sheets(
                samples,
                output_dir=output_dir,
                image_kind="board",
                columns=columns,
                tile_width=tile_width,
                tile_height=tile_height,
                page_size=page_size,
            )
        )

    manifest = {
        "vod_url": vod_url,
        "start_sec": start_sec,
        "duration_sec": duration_sec,
        "sample_interval_sec": sample_interval_sec,
        "sampling_mode": sampling_mode,
        "sample_count": len(samples),
        "samples": [
            {
                "timestamp_sec": sample.timestamp_sec,
                "timestamp": _format_timestamp(sample.timestamp_sec),
                "full_frame_path": str(sample.full_frame_path),
                "board_frame_path": None if sample.board_frame_path is None else str(sample.board_frame_path),
            }
            for sample in samples
        ],
        "contact_sheets": [str(path) for path in sheet_paths],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vod-url", required=True)
    parser.add_argument("--start", default="0", help="Raw seconds or HH:MM:SS")
    parser.add_argument("--duration", type=float, required=True)
    parser.add_argument("--sample-interval", type=float, default=300.0)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--roi-config", default="config/rois.example.json")
    parser.add_argument("--crop-mode", choices=("full", "board", "both"), default="both")
    parser.add_argument(
        "--sampling-mode",
        choices=("export", "decode"),
        default="export",
        help="Use per-timestamp exports for sparse sheets, or decode one continuous sampled window.",
    )
    parser.add_argument("--stream-quality", default="best")
    parser.add_argument("--ffmpeg-path", default="ffmpeg")
    parser.add_argument("--process-timeout", type=float, default=900.0)
    parser.add_argument("--vod-cache-dir", default=None)
    parser.add_argument("--cache-policy", choices=("off", "read", "write", "refresh"), default="off")
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--tile-width", type=int, default=480)
    parser.add_argument("--tile-height", type=int, default=300)
    parser.add_argument("--page-size", type=int, default=24)
    return parser


def main() -> int:
    args = _build_arg_parser().parse_args()
    manifest = create_contact_sheet(
        vod_url=args.vod_url,
        start_sec=_parse_time_offset(args.start),
        duration_sec=args.duration,
        sample_interval_sec=args.sample_interval,
        output_dir=Path(args.output_dir),
        roi_config_path=Path(args.roi_config) if args.roi_config else None,
        ffmpeg_path=args.ffmpeg_path,
        process_timeout_sec=args.process_timeout,
        stream_quality=args.stream_quality,
        vod_cache_dir=args.vod_cache_dir,
        cache_policy=args.cache_policy,
        crop_mode=args.crop_mode,
        sampling_mode=args.sampling_mode,
        columns=args.columns,
        tile_width=args.tile_width,
        tile_height=args.tile_height,
        page_size=args.page_size,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
