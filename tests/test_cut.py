"""cut 阶段测试：跨文件切片、x264/copy/NVENC、章节、对照表与断点复用。"""

from __future__ import annotations

import shutil
import subprocess

import pytest

from lecture_cutter.cut import CutOptions, run_cut
from lecture_cutter.timeline import load_or_build_timeline
from lecture_cutter.utils import CutterError

requires_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="需要 ffmpeg 与 ffprobe 在 PATH 中",
)


def _plan(timeline, ranges: list[tuple[float, float, str]]) -> dict:
    items = [
        {"s": start, "e": end, "topic": topic, "demo": False}
        for start, end, topic in ranges
    ]
    kept = sum(end - start for start, end, _ in ranges)
    return {"total": timeline.total, "kept": kept, "ranges": items}


def _nvenc_available() -> bool:
    if shutil.which("ffmpeg") is None:
        return False
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:size=160x90:rate=10",
        "-t",
        "1",
        "-c:v",
        "h264_nvenc",
        "-f",
        "null",
        "-",
    ]
    process = subprocess.run(command, capture_output=True)
    return process.returncode == 0


NVENCS_AVAILABLE = _nvenc_available()


@requires_ffmpeg
def test_cut_x264_cross_file_and_chapters(make_scene, tmp_path, probe_json) -> None:
    scene = make_scene("测试 场次", durations=(8, 8, 8))
    timeline = load_or_build_timeline(scene, scene / "_work")
    plan = _plan(timeline, [(6, 10, "跨文件一"), (12, 18, "跨文件二")])
    out_dir = tmp_path / "输出 目录"

    result = run_cut(
        scene,
        timeline,
        plan,
        CutOptions(encoder="x264", cq=23, out_dir=out_dir),
    )

    assert result.output == out_dir / "测试 场次_condensed.mp4"
    assert result.output.exists()
    assert result.index_file.exists()
    assert len(result.segments) == 2
    assert len(list((scene / "_work" / "clips").glob("*.mp4"))) == 4
    assert 9.0 <= result.duration <= 11.0

    chapters = probe_json(result.output, "-show_chapters").get("chapters", [])
    assert len(chapters) == 2
    assert "跨文件一" in chapters[0]["tags"]["title"]
    assert "0:00:06" in chapters[0]["tags"]["title"]
    assert "跨文件二" in chapters[1]["tags"]["title"]
    assert "0:00:12" in chapters[1]["tags"]["title"]

    streams = probe_json(result.output, "-show_streams").get("streams", [])
    assert {"video", "audio"} <= {stream["codec_type"] for stream in streams}

    index_text = result.index_file.read_text(encoding="utf-8")
    assert "<-" in index_text
    assert "跨文件一" in index_text
    assert "part1.mp4" in index_text


@requires_ffmpeg
def test_cut_copy_mode(make_scene, probe_json) -> None:
    scene = make_scene("copy场次", durations=(8, 8, 8))
    timeline = load_or_build_timeline(scene, scene / "_work")
    plan = _plan(timeline, [(6, 14, "跨文件")])

    result = run_cut(scene, timeline, plan, CutOptions(encoder="copy"))

    assert result.output.exists()
    assert len(result.segments) == 1
    assert len(list((scene / "_work" / "clips").glob("*.mkv"))) == 2
    chapters = probe_json(result.output, "-show_chapters").get("chapters", [])
    assert len(chapters) == 1
    assert "跨文件" in chapters[0]["tags"]["title"]
    assert 7.0 <= result.duration <= 9.5


@requires_ffmpeg
def test_cut_reuses_existing_clips(make_scene) -> None:
    scene = make_scene("续跑场次", durations=(8, 8))
    timeline = load_or_build_timeline(scene, scene / "_work")
    plan = _plan(timeline, [(6, 10, "续跑")])

    first = run_cut(scene, timeline, plan, CutOptions(encoder="x264"))
    clip_dir = scene / "_work" / "clips"
    before = {item.name: item.stat().st_mtime_ns for item in clip_dir.glob("*.mp4")}
    assert len(before) == 2

    second = run_cut(scene, timeline, plan, CutOptions(encoder="x264"))
    after = {item.name: item.stat().st_mtime_ns for item in clip_dir.glob("*.mp4")}

    assert before == after
    assert first.duration == pytest.approx(second.duration, abs=0.1)
    assert len(list(clip_dir.glob("*.mp4"))) == 2


@requires_ffmpeg
def test_cut_rejects_plan_total_mismatch(make_scene) -> None:
    scene = make_scene("不一致场次", durations=(8, 8))
    timeline = load_or_build_timeline(scene, scene / "_work")
    plan = _plan(timeline, [(0, 8, "整段")])
    plan["total"] = timeline.total + 10

    with pytest.raises(CutterError) as exc_info:
        run_cut(scene, timeline, plan, CutOptions(encoder="x264"))
    assert "不一致" in str(exc_info.value)


@requires_ffmpeg
@pytest.mark.skipif(not NVENCS_AVAILABLE, reason="NVENC 不可用，自动跳过")
def test_cut_nvenc(make_scene) -> None:
    scene = make_scene("nvenc场次", durations=(8, 8))
    timeline = load_or_build_timeline(scene, scene / "_work")
    plan = _plan(timeline, [(0, 8, "NVENC")])

    result = run_cut(scene, timeline, plan, CutOptions(encoder="nvenc", cq=23))
    assert result.output.exists()
    assert 7.0 <= result.duration <= 9.5
