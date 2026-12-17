"""场次时间线：自然排序、ffprobe 时长、整场偏移、跨文件区间拆分。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .utils import (
    CutterError,
    atomic_write_json,
    clamp,
    format_hms,
    info,
    natural_sort_key,
    probe_duration,
    read_json,
)

VIDEO_EXTENSIONS = {
    ".mp4",
    ".mkv",
    ".flv",
    ".ts",
    ".mov",
    ".m4v",
    ".webm",
    ".avi",
}


@dataclass
class TimelineFile:
    path: str
    name: str
    size: int
    duration: float
    start: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "name": self.name,
            "size": self.size,
            "duration": round(self.duration, 3),
            "start": round(self.start, 3),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TimelineFile":
        return cls(
            path=str(data["path"]),
            name=str(data["name"]),
            size=int(data.get("size", 0)),
            duration=float(data["duration"]),
            start=float(data["start"]),
        )


@dataclass
class Timeline:
    total: float
    files: list[TimelineFile] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "total": round(self.total, 3),
            "files": [item.to_dict() for item in self.files],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Timeline":
        files = [TimelineFile.from_dict(item) for item in data.get("files", [])]
        total = float(data.get("total", 0.0))
        if total <= 0 and files:
            last = files[-1]
            total = last.start + last.duration
        return cls(total=total, files=files)

    def file_end(self, index: int) -> float:
        item = self.files[index]
        return item.start + item.duration

    def file_for_time(self, seconds: float) -> int:
        for index, item in enumerate(self.files):
            if item.start <= seconds < item.start + item.duration:
                return index
        return max(0, len(self.files) - 1)


def list_videos(folder: Path) -> list[Path]:
    folder = Path(folder)
    if not folder.is_dir():
        raise CutterError(f"找不到文件夹：{folder}\n请检查路径是否正确。")
    videos = [
        item
        for item in folder.iterdir()
        if item.is_file() and item.suffix.lower() in VIDEO_EXTENSIONS
    ]
    videos.sort(key=lambda item: natural_sort_key(item.name))
    if not videos:
        suffix_text = "、".join(sorted(VIDEO_EXTENSIONS))
        raise CutterError(
            f"文件夹中没有找到视频文件：{folder}\n支持的后缀：{suffix_text}"
        )
    return videos


def build_timeline(folder: Path) -> Timeline:
    videos = list_videos(folder)
    files: list[TimelineFile] = []
    start = 0.0
    info(f"[时间线] 共发现 {len(videos)} 个视频文件，正在读取时长……")
    for index, video in enumerate(videos, start=1):
        info(f"  [{index}/{len(videos)}] {video.name}")
        duration = probe_duration(video)
        if duration <= 0:
            raise CutterError(f"视频时长为 0，文件可能损坏：{video}")
        size = video.stat().st_size
        files.append(
            TimelineFile(
                path=str(video.resolve()),
                name=video.name,
                size=size,
                duration=duration,
                start=start,
            )
        )
        start += duration
    return Timeline(total=start, files=files)


def _cached_timeline_matches(data: Any, videos: list[Path]) -> bool:
    if not isinstance(data, dict):
        return False
    items = data.get("files")
    if not isinstance(items, list) or len(items) != len(videos):
        return False
    for item, video in zip(items, videos):
        if not isinstance(item, dict):
            return False
        if item.get("name") != video.name:
            return False
        try:
            if int(item.get("size", -1)) != video.stat().st_size:
                return False
            if float(item.get("duration", 0)) <= 0:
                return False
            float(item.get("start", 0))
        except (TypeError, ValueError):
            return False
    return True


def load_or_build_timeline(folder: Path, work_dir: Path) -> Timeline:
    """优先使用与当前文件列表匹配的 timeline.json，否则重新 probe。"""
    videos = list_videos(folder)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    cache_path = work_dir / "timeline.json"
    cached = read_json(cache_path, None)
    if _cached_timeline_matches(cached, videos):
        timeline = Timeline.from_dict(cached)
        paths_changed = False
        for item, video in zip(timeline.files, videos):
            current_path = str(video.resolve())
            if item.path != current_path:
                item.path = current_path
                paths_changed = True
        if paths_changed:
            atomic_write_json(cache_path, timeline.to_dict())
        info("[时间线] 命中缓存 timeline.json（文件列表与大小一致）")
    else:
        timeline = build_timeline(folder)
        atomic_write_json(cache_path, timeline.to_dict())

    info(
        f"[时间线] 文件顺序如下（总时长 {format_hms(timeline.total)}，"
        f"{timeline.total:.1f} 秒），请核对："
    )
    for index, item in enumerate(timeline.files, start=1):
        info(
            f"  {index}. {item.name}  时长 {format_hms(item.duration)}  "
            f"整场起点 {format_hms(item.start)}"
        )
    return timeline


def split_by_files(
    timeline: Timeline, start: float, end: float
) -> list[tuple[int, float, float]]:
    """把整场时间区间拆成 (文件序号, 文件内起点, 文件内终点)；小于 0.5 秒的碎片丢弃。"""
    low = clamp(float(start), 0.0, timeline.total)
    high = clamp(float(end), 0.0, timeline.total)
    if high <= low:
        return []
    pieces: list[tuple[int, float, float]] = []
    for index, item in enumerate(timeline.files):
        overlap_start = max(low, item.start)
        overlap_end = min(high, item.start + item.duration)
        length = overlap_end - overlap_start
        if length >= 0.5:
            pieces.append(
                (
                    index,
                    overlap_start - item.start,
                    overlap_end - item.start,
                )
            )
    return pieces


def format_mapping(timeline: Timeline, start: float, end: float) -> str:
    """格式化为『文件名 @ 文件内起止』，跨文件时用 + 连接。"""
    pieces = split_by_files(timeline, start, end)
    if not pieces:
        return ""
    parts: list[str] = []
    for index, file_start, file_end in pieces:
        item = timeline.files[index]
        parts.append(
            f"{item.name} @ {format_hms(file_start)}-{format_hms(file_end)}"
        )
    return " + ".join(parts)
