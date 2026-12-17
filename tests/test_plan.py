"""plan 阶段测试：合并、最短长度、余量、剔除报告与沉默演示保护。"""

from __future__ import annotations

import shutil

import pytest

from lecture_cutter.activity import ActivityCache, compute_span_activity
from lecture_cutter.plan import PlanOptions, build_plan
from lecture_cutter.timeline import load_or_build_timeline

requires_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="需要 ffmpeg 与 ffprobe 在 PATH 中",
)


def _sentence(index: int, start: float, end: float, text: str = "内容") -> dict:
    return {"i": index, "s": start, "e": end, "t": text}


def test_plan_merges_teach_and_builds_removed_report() -> None:
    sentences = [
        _sentence(1, 100, 110),
        _sentence(2, 115, 125),
        _sentence(3, 130, 140),
        _sentence(4, 300, 310, "游戏真好玩"),
        _sentence(5, 500, 520),
    ]
    labels = {
        1: {"label": "teach", "topic": "知识点A"},
        2: {"label": "chat", "topic": "闲聊"},
        3: {"label": "teach", "topic": "知识点A"},
        4: {"label": "chat", "topic": "游戏"},
        5: {"label": "teach", "topic": "知识点C"},
    }
    options = PlanOptions(
        activity=False,
        merge_gap=20,
        min_len=20,
        pad_before=0,
        pad_after=0,
        max_internal_gap=120,
    )
    result = build_plan(sentences, labels, 1000, options)

    assert result.plan["ranges"] == [
        {"s": 100.0, "e": 140.0, "topic": "知识点A", "demo": False},
        {"s": 500.0, "e": 520.0, "topic": "知识点C", "demo": False},
    ]
    assert result.plan["kept"] == 60.0
    assert result.stats.unlabeled == 0
    assert result.stats.teach_segments == 3

    summaries = {(item["s"], item["e"]): item["summary"] for item in result.removed}
    assert summaries[(0.0, 100.0)] == "(无语音)"
    assert summaries[(140.0, 500.0)] == "chat:游戏"
    assert summaries[(520.0, 1000.0)] == "(无语音)"


def test_plan_drops_short_teach_and_marks_report() -> None:
    sentences = [_sentence(1, 100, 110)]
    labels = {1: {"label": "teach", "topic": "短知识点"}}
    options = PlanOptions(
        activity=False,
        merge_gap=0,
        min_len=30,
        pad_before=0,
        pad_after=0,
    )
    result = build_plan(sentences, labels, 500, options)
    assert result.plan["ranges"] == []
    assert result.plan["kept"] == 0
    assert result.removed[0]["summary"] == "教学片段(过短被舍)"
    assert result.stats.dropped_short == 1


def test_plan_padding_merges_overlapping_segments() -> None:
    sentences = [_sentence(1, 0, 10), _sentence(2, 20, 30)]
    labels = {
        1: {"label": "teach", "topic": "A"},
        2: {"label": "teach", "topic": "B"},
    }
    options = PlanOptions(
        activity=False,
        merge_gap=0,
        min_len=5,
        pad_before=3,
        pad_after=8,
        max_internal_gap=5,
    )
    result = build_plan(sentences, labels, 100, options)
    assert len(result.plan["ranges"]) == 1
    only = result.plan["ranges"][0]
    assert only["s"] == 0.0
    assert only["e"] == 38.0
    assert only["topic"] == "A / B"


def test_plan_unlabelled_sentences_default_to_teach() -> None:
    sentences = [
        _sentence(1, 0, 10),
        _sentence(2, 100, 110),
        _sentence(3, 200, 210),
    ]
    options = PlanOptions(
        activity=False,
        merge_gap=0,
        min_len=1,
        pad_before=0,
        pad_after=0,
        max_internal_gap=50,
    )
    result = build_plan(sentences, {}, 300, options)
    assert result.stats.unlabeled == 3
    assert len(result.plan["ranges"]) == 3


@requires_ffmpeg
def test_silent_static_video_is_not_kept(make_scene, tmp_path) -> None:
    scene = make_scene("静止演示", durations=(8, 8, 8), patterns=("color",) * 3)
    timeline = load_or_build_timeline(scene, scene / "_work")
    sentences = [_sentence(1, 1, 2, "同学们好")]
    labels = {1: {"label": "teach", "topic": "开场"}}
    options = PlanOptions(
        activity=True,
        merge_gap=1,
        min_len=1,
        pad_before=0,
        pad_after=0,
        max_internal_gap=120,
        sparse_cpm=60,
        activity_min_span=4,
        activity_min=0.35,
    )
    cache = ActivityCache(scene / "_work" / "activity.json")

    def activity_fn(start: float, end: float) -> float | None:
        return compute_span_activity(timeline, start, end, None, cache)

    result = build_plan(sentences, labels, timeline.total, options, activity_fn)

    assert result.stats.demo_candidates >= 1
    assert result.stats.demo_segments == 0
    assert len(result.plan["ranges"]) == 1
    assert "操作演示" not in result.plan["ranges"][0]["topic"]
    assert (scene / "_work" / "activity.json").exists()


@requires_ffmpeg
def test_silent_active_video_is_kept_as_demo(make_scene) -> None:
    scene = make_scene("操作演示", durations=(8, 8, 8), patterns=("testsrc2",) * 3)
    timeline = load_or_build_timeline(scene, scene / "_work")
    sentences = [_sentence(1, 1, 2, "同学们好")]
    labels = {1: {"label": "teach", "topic": "开场"}}
    options = PlanOptions(
        activity=True,
        merge_gap=1,
        min_len=1,
        pad_before=0,
        pad_after=0,
        max_internal_gap=120,
        sparse_cpm=60,
        activity_min_span=4,
        activity_min=0.35,
    )
    cache = ActivityCache(scene / "_work" / "activity.json")

    def activity_fn(start: float, end: float) -> float | None:
        return compute_span_activity(timeline, start, end, None, cache)

    result = build_plan(sentences, labels, timeline.total, options, activity_fn)

    assert result.stats.demo_candidates >= 1
    assert result.stats.demo_segments == 1
    assert len(result.plan["ranges"]) == 1
    assert "操作演示" in result.plan["ranges"][0]["topic"]
    assert result.plan["ranges"][0]["e"] > 20
