"""画面活跃度：只解码关键帧，判断「安静但画面在动」的演示片段。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .timeline import Timeline, split_by_files
from .utils import (
    CutterError,
    atomic_write_json,
    read_json,
    run_ffmpeg,
)

_FRAME_WIDTH = 160
_FRAME_HEIGHT = 90
_FRAME_BYTES = _FRAME_WIDTH * _FRAME_HEIGHT
_DIFF_THRESHOLD = 20
_CHANGED_PIXEL_RATIO = 0.003
_MIN_PAIRS = 3


@dataclass
class ActivityCache:
    path: Path
    entries: dict[str, Any] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        raw = read_json(self.path, None)
        entries = raw.get("entries") if isinstance(raw, dict) else None
        self.entries = entries if isinstance(entries, dict) else {}

    @staticmethod
    def key(start: float, end: float, crop: str | None) -> str:
        return f"{float(start):.3f}|{float(end):.3f}|{crop or ''}"

    def get(self, start: float, end: float, crop: str | None) -> tuple[bool, float | None]:
        key = self.key(start, end, crop)
        if key not in self.entries:
            return False, None
        value = self.entries[key]
        if isinstance(value, (int, float)):
            return True, float(value)
        return True, None

    def put(
        self, start: float, end: float, crop: str | None, value: float | None
    ) -> None:
        key = self.key(start, end, crop)
        self.entries[key] = None if value is None else round(float(value), 4)
        atomic_write_json(
            self.path,
            {"version": 1, "entries": self.entries},
        )


def normalize_crop(crop: str | None) -> str:
    text = (crop or "").strip()
    if text and not text.startswith("crop="):
        text = f"crop={text}"
    return text


def _keyframe_options(
    source: Path,
    start: float,
    duration: float,
    crop: str | None,
) -> list[str]:
    filters: list[str] = []
    crop_expr = normalize_crop(crop)
    if crop_expr:
        filters.append(crop_expr)
    filters.extend(["scale=160:90", "format=gray"])
    return [
        "-v",
        "error",
        "-skip_frame",
        "nokey",
        "-ss",
        f"{start:.3f}",
        "-t",
        f"{duration:.3f}",
        "-i",
        str(source),
        "-an",
        "-vf",
        ",".join(filters),
    ]


def _read_keyframes(
    source: Path,
    start: float,
    duration: float,
    crop: str | None,
) -> bytes:
    base = _keyframe_options(source, start, duration, crop)
    tail = ["-f", "rawvideo", "-pix_fmt", "gray", "-"]
    try:
        return run_ffmpeg(
            [*base, "-fps_mode", "passthrough", *tail],
            capture_stdout=True,
        )
    except CutterError as exc:
        message = str(exc)
        lowered = message.lower()
        if "fps_mode" in lowered and (
            "unrecognized" in lowered
            or "not found" in lowered
            or "invalid" in lowered
        ):
            from .utils import info

            info("[活跃度] 当前 ffmpeg 不支持 -fps_mode，回退到 -vsync 0。")
            return run_ffmpeg(
                [*base, "-vsync", "0", *tail],
                capture_stdout=True,
            )
        raise


def _decode_stats(
    source: Path,
    start: float,
    duration: float,
    crop: str | None,
) -> tuple[int, int]:
    """返回 (相邻关键帧对数, 其中判定为有变化的对数)。"""
    raw = _read_keyframes(source, start, duration, crop)
    frame_count = len(raw) // _FRAME_BYTES
    if frame_count < 2:
        return 0, 0

    frames = np.frombuffer(
        raw[: frame_count * _FRAME_BYTES], dtype=np.uint8
    ).reshape(frame_count, _FRAME_HEIGHT, _FRAME_WIDTH)

    changed_pairs = 0
    previous = frames[0].astype(np.int16)
    for index in range(1, frame_count):
        current = frames[index].astype(np.int16)
        diff = np.abs(current - previous)
        if float((diff > _DIFF_THRESHOLD).mean()) > _CHANGED_PIXEL_RATIO:
            changed_pairs += 1
        previous = current
    return frame_count - 1, changed_pairs


def compute_span_activity(
    timeline: Timeline,
    start: float,
    end: float,
    crop: str | None,
    cache: ActivityCache,
) -> float | None:
    """计算整场时间区间内的关键帧活跃度；样本太少返回 None。"""
    crop_expr = normalize_crop(crop)
    found, cached = cache.get(start, end, crop_expr)
    if found:
        return cached

    pieces = split_by_files(timeline, start, end)
    total_pairs = 0
    changed_pairs = 0
    for index, file_start, file_end in pieces:
        item = timeline.files[index]
        stats = _decode_stats(
            Path(item.path),
            file_start,
            file_end - file_start,
            crop_expr,
        )
        total_pairs += stats[0]
        changed_pairs += stats[1]

    if total_pairs < _MIN_PAIRS:
        cache.put(start, end, crop_expr, None)
        return None

    activity = changed_pairs / total_pairs
    cache.put(start, end, crop_expr, activity)
    return activity
