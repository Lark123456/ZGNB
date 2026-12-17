"""cut 阶段测试：跨文件切片、x264/copy/NVENC、章节、对照表与断点复用。"""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest

import lecture_cutter.cut as cut_module
from lecture_cutter.cut import (
    CutOptions,
    _concat_failure_advice,
    run_cut,
)
from lecture_cutter.plan import write_plan_outputs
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


@requires_ffmpeg
def test_chapter_and_index_limit_topics_but_plan_keeps_all(
    make_scene, probe_json
) -> None:
    scene = make_scene("主题截断", durations=(8,))
    timeline = load_or_build_timeline(scene, scene / "_work")
    full_topic = "主题一 / 主题二 / 主题三 / 主题四"
    display_topic = "主题一 / 主题二 / 主题三…"
    plan = _plan(timeline, [(0, 4, full_topic)])

    write_plan_outputs(
        scene / "_work",
        plan,
        [],
        timeline,
    )
    result = run_cut(scene, timeline, plan, CutOptions(encoder="x264"))

    plan_json = json.loads((scene / "_work" / "plan.json").read_text(encoding="utf-8"))
    assert plan_json["ranges"][0]["topic"] == full_topic
    assert full_topic in (scene / "_work" / "plan.txt").read_text(encoding="utf-8")

    chapters = probe_json(result.output, "-show_chapters")["chapters"]
    assert len(chapters) == 1
    title = chapters[0]["tags"]["title"]
    assert display_topic in title
    assert "主题四" not in title

    index_text = result.index_file.read_text(encoding="utf-8")
    assert display_topic in index_text
    assert "主题四" not in index_text
    assert full_topic not in index_text


def test_concat_error_advice_only_for_media_parameter_mismatch() -> None:
    raw_error = (
        "命令执行失败（退出码 1）：\nffmpeg -f concat -i concat.txt\n"
        "--- 错误输出末尾 1500 字符 ---\n"
        "concat.txt: No such file or directory"
    )
    assert _concat_failure_advice(raw_error) == ""

    unrelated_parameter = raw_error.replace(
        "concat.txt: No such file or directory",
        "width=160 height=90",
    )
    assert _concat_failure_advice(unrelated_parameter) == ""

    mismatch_error = raw_error.replace(
        "concat.txt: No such file or directory",
        "Stream 0:0: codec parameters mismatch: resolution changed 1920x1080 -> 1280x720",
    )
    advice = _concat_failure_advice(mismatch_error)
    assert "分辨率" not in advice
    assert "媒体参数可能不一致" in advice
    assert "--encoder x264" in advice


@requires_ffmpeg
def test_run_cut_concat_error_puts_ffmpeg_error_first(
    make_scene, monkeypatch
) -> None:
    scene = make_scene("拼接失败", durations=(8,))
    timeline = load_or_build_timeline(scene, scene / "_work")
    plan = _plan(timeline, [(0, 4, "测试")])
    original_error = (
        "命令执行失败（退出码 1）：\nffmpeg -f concat\n"
        "--- 错误输出末尾 1500 字符 ---\n"
        "moov atom not found"
    )

    real_run_ffmpeg = cut_module.run_ffmpeg

    def fail_concat(args, **kwargs):
        if "-f" in args and "concat" in args:
            raise CutterError(original_error)
        return real_run_ffmpeg(args, **kwargs)

    monkeypatch.setattr(cut_module, "run_ffmpeg", fail_concat)

    with pytest.raises(CutterError) as exc_info:
        run_cut(scene, timeline, plan, CutOptions(encoder="x264"))

    message = str(exc_info.value)
    assert message.startswith(original_error)
    assert "拼接失败。常见原因" not in message
    assert "--encoder x264 重新编码" not in message


@requires_ffmpeg
def test_clean_clips_keeps_clips_when_final_duration_validation_fails(
    make_scene, monkeypatch
) -> None:
    scene = make_scene("校验失败不清理", durations=(8,))
    timeline = load_or_build_timeline(scene, scene / "_work")
    plan = _plan(timeline, [(0, 4, "测试")])
    real_probe_duration = cut_module.probe_duration

    def fail_final_probe(path):
        if path.name.endswith("_condensed.mp4"):
            raise CutterError("无法读取成片时长")
        return real_probe_duration(path)

    monkeypatch.setattr(cut_module, "probe_duration", fail_final_probe)

    with pytest.raises(CutterError, match="无法读取成片时长"):
        run_cut(
            scene,
            timeline,
            plan,
            CutOptions(encoder="x264", clean_clips=True),
        )

    assert (scene / "_work" / "clips").is_dir()
    assert list((scene / "_work" / "clips").glob("*.mp4"))


@requires_ffmpeg
def test_clean_clips_keeps_clips_when_duration_differs_materially(
    make_scene, monkeypatch
) -> None:
    scene = make_scene("时长偏差不清理", durations=(8,))
    timeline = load_or_build_timeline(scene, scene / "_work")
    plan = _plan(timeline, [(0, 4, "测试")])
    real_probe_duration = cut_module.probe_duration

    def inflate_final_duration(path):
        duration = real_probe_duration(path)
        if path.name.endswith("_condensed.mp4"):
            return duration + 30.0
        return duration

    monkeypatch.setattr(cut_module, "probe_duration", inflate_final_duration)

    result = run_cut(
        scene,
        timeline,
        plan,
        CutOptions(encoder="x264", clean_clips=True),
    )

    assert result.output.exists()
    assert result.index_file.exists()
    assert (scene / "_work" / "clips").is_dir()
    assert list((scene / "_work" / "clips").glob("*.mp4"))
