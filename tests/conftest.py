from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _ffmpeg() -> str | None:
    return shutil.which("ffmpeg")


def _ffprobe() -> str | None:
    return shutil.which("ffprobe")


requires_ffmpeg = pytest.mark.skipif(
    _ffmpeg() is None or _ffprobe() is None,
    reason="需要 ffmpeg 与 ffprobe 在 PATH 中",
)


@pytest.fixture
def make_video(tmp_path: Path) -> Callable[..., Path]:
    def _make(
        path: Path,
        seconds: float = 8.0,
        pattern: str = "testsrc2",
        fps: int = 10,
    ) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if pattern == "testsrc2":
            video_source = f"testsrc2=size=160x90:rate={fps}"
        else:
            video_source = f"color=c=black:size=160x90:rate={fps}"
        keyframe_interval = max(1, fps * 2)
        command = [
            _ffmpeg() or "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            video_source,
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=16000",
            "-t",
            str(seconds),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-g",
            str(keyframe_interval),
            "-keyint_min",
            str(keyframe_interval),
            "-sc_threshold",
            "0",
            "-c:a",
            "aac",
            "-b:a",
            "64k",
            "-shortest",
            str(path),
        ]
        process = subprocess.run(command, capture_output=True, text=True)
        if process.returncode != 0:
            raise RuntimeError(f"生成测试视频失败：\n{process.stderr[-1500:]}")
        return path

    return _make


@pytest.fixture
def make_scene(
    make_video: Callable[..., Path], tmp_path: Path
) -> Callable[..., Path]:
    def _make(
        name: str = "scene",
        durations: tuple[float, ...] = (8.0, 8.0, 8.0),
        patterns: tuple[str, ...] | None = None,
    ) -> Path:
        scene = tmp_path / name
        scene.mkdir(parents=True, exist_ok=True)
        actual_patterns = patterns or tuple("testsrc2" for _ in durations)
        for index, (duration, pattern) in enumerate(
            zip(durations, actual_patterns), start=1
        ):
            make_video(scene / f"part{index}.mp4", duration, pattern)
        return scene

    return _make


@pytest.fixture
def probe_json() -> Callable[..., dict[str, Any]]:
    def _probe(path: Path, *args: str) -> dict[str, Any]:
        command = [
            _ffprobe() or "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            *args,
            str(path),
        ]
        process = subprocess.run(command, capture_output=True, text=True)
        if process.returncode != 0:
            raise RuntimeError(f"ffprobe 失败：\n{process.stderr[-1500:]}")
        return json.loads(process.stdout)

    return _probe
