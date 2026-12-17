"""端到端：伪造转写 + 伪造判断 -> plan -> cut -> 可播放 MP4 与章节。"""

from __future__ import annotations

import shutil

import pytest

from lecture_cutter.cut import CutOptions, run_cut
from lecture_cutter.plan import PlanOptions, build_plan, write_plan_outputs
from lecture_cutter.timeline import load_or_build_timeline
from lecture_cutter.utils import probe_duration

requires_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="需要 ffmpeg 与 ffprobe 在 PATH 中",
)


@requires_ffmpeg
def test_end_to_end_plan_and_cut(make_scene, probe_json) -> None:
    scene = make_scene("完整流程", durations=(8, 8, 8))
    work = scene / "_work"
    timeline = load_or_build_timeline(scene, work)

    sentences = [
        {"i": 1, "s": 1.0, "e": 3.0, "t": "我们先看第一个概念"},
        {"i": 2, "s": 5.0, "e": 7.0, "t": "这是它的用法"},
        {"i": 3, "s": 10.0, "e": 12.0, "t": "中午吃了什么"},
        {"i": 4, "s": 20.0, "e": 22.0, "t": "最后总结一下"},
    ]
    labels = {
        1: {"label": "teach", "topic": "概念一"},
        2: {"label": "teach", "topic": "用法"},
        3: {"label": "chat", "topic": "午饭"},
        4: {"label": "teach", "topic": "总结"},
    }
    options = PlanOptions(
        activity=False,
        merge_gap=1.5,
        min_len=1,
        pad_before=0,
        pad_after=0,
        max_internal_gap=1,
    )
    result = build_plan(sentences, labels, timeline.total, options)
    write_plan_outputs(work, result.plan, result.removed, timeline)

    ranges = result.plan["ranges"]
    assert len(ranges) == 3
    assert (work / "plan.json").exists()
    assert (work / "plan.txt").exists()
    assert (work / "removed.txt").exists()

    cut_result = run_cut(
        scene,
        timeline,
        result.plan,
        CutOptions(encoder="x264", cq=23),
    )
    assert cut_result.output.exists()
    assert probe_duration(cut_result.output) == pytest.approx(6.0, abs=0.8)

    chapters = probe_json(cut_result.output, "-show_chapters").get("chapters", [])
    assert len(chapters) == len(ranges)
    titles = [item["tags"]["title"] for item in chapters]
    assert "概念一" in titles[0]
    assert "总结" in titles[-1]
    assert "0:00:20" in titles[-1]
