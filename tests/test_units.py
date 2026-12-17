"""纯函数单元测试：自然排序、区间拆分、窗口、容错解析、转义、合并。"""

from __future__ import annotations

import os

import pytest

from lecture_cutter.judge import build_windows, parse_ranges
from lecture_cutter.plan import complement_spans, merge_spans
from lecture_cutter.timeline import Timeline, TimelineFile, split_by_files
from lecture_cutter.utils import (
    CutterError,
    ff_escape,
    format_hms,
    load_env_file,
    natural_sort_key,
    require_ffmpeg,
)


def _timeline() -> Timeline:
    return Timeline(
        total=30.0,
        files=[
            TimelineFile("a", "part1.mp4", 1, 10.0, 0.0),
            TimelineFile("b", "part2.mp4", 1, 10.0, 10.0),
            TimelineFile("c", "part3.mp4", 1, 10.0, 20.0),
        ],
    )


def test_natural_sort_part2_before_part10() -> None:
    names = ["part10.mp4", "part1.mp4", "part2.mp4", "第3场.mp4"]
    ordered = sorted(names, key=natural_sort_key)
    assert ordered[:3] == ["part1.mp4", "part2.mp4", "part10.mp4"]
    assert ordered[3] == "第3场.mp4"


def test_natural_sort_chinese_numerals() -> None:
    names = [
        "531第六部分.mkv",
        "531第一部分.mkv",
        "531第三部分.mkv",
        "531第二部分.mkv",
        "531第五部分.mkv",
        "531第四部分.mkv",
    ]
    assert sorted(names, key=natural_sort_key) == [
        "531第一部分.mkv",
        "531第二部分.mkv",
        "531第三部分.mkv",
        "531第四部分.mkv",
        "531第五部分.mkv",
        "531第六部分.mkv",
    ]
    assert sorted(
        ["第十一集.mp4", "第二集.mp4", "第十集.mp4"], key=natural_sort_key
    ) == ["第二集.mp4", "第十集.mp4", "第十一集.mp4"]


def test_split_by_files_across_boundaries() -> None:
    timeline = _timeline()
    assert split_by_files(timeline, 8.0, 22.0) == [
        (0, 8.0, 10.0),
        (1, 0.0, 10.0),
        (2, 0.0, 2.0),
    ]
    assert split_by_files(timeline, 10.0, 20.0) == [(1, 0.0, 10.0)]
    assert split_by_files(timeline, 25.0, 40.0) == [(2, 5.0, 10.0)]
    assert split_by_files(timeline, 5.0, 5.0) == []


def test_split_by_files_drops_fragments_shorter_than_half_second() -> None:
    timeline = _timeline()
    assert split_by_files(timeline, 0.0, 0.3) == []
    assert split_by_files(timeline, 9.8, 10.2) == []
    assert split_by_files(timeline, 9.4, 10.2) == [(0, 9.4, 10.0)]
    assert split_by_files(timeline, 9.5, 10.5) == [
        (0, 9.5, 10.0),
        (1, 0.0, 0.5),
    ]


def test_ff_escape() -> None:
    assert ff_escape(r"a=b;c#d\e") == r"a\=b\;c\#d\\e"
    assert ff_escape("第一行\n第二行") == "第一行 第二行"
    assert ff_escape("普通标题") == "普通标题"


def test_format_hms() -> None:
    assert format_hms(0) == "0:00:00"
    assert format_hms(59.6) == "0:01:00"
    assert format_hms(3661) == "1:01:01"


def test_merge_spans() -> None:
    spans = [(0, 10), (20, 30), (35, 40), (39, 50)]
    assert merge_spans(spans, gap=5) == [(0, 10), (20, 50)]
    assert merge_spans(spans, gap=4) == [(0, 10), (20, 30), (35, 50)]
    assert merge_spans([(10, 20), (0, 5)], gap=0) == [(0, 5), (10, 20)]


def test_complement_spans() -> None:
    assert complement_spans([(10, 20), (30, 40)], 50) == [
        (0, 10),
        (20, 30),
        (40, 50),
    ]
    assert complement_spans([(0, 50)], 50) == []
    assert complement_spans([], 50) == [(0, 50)]


def test_build_windows_coverage_and_context() -> None:
    sentences = [
        {"i": index, "s": (index - 1) * 10.0, "e": (index - 1) * 10.0 + 5.0, "t": "内容"}
        for index in range(1, 101)
    ]
    windows = build_windows(sentences, window_seconds=240, max_sentences=150)
    assert windows[0].lo == 1
    assert windows[-1].hi == 100
    assert windows[0].before == []
    assert len(windows[0].after) == 3
    assert windows[-1].after == []
    assert len(windows[-1].before) == 6
    for current, following in zip(windows, windows[1:]):
        assert following.lo == current.hi + 1
    for window in windows:
        assert len(window.sentences) <= 150
        assert window.sentences[0]["i"] == window.lo
        assert window.sentences[-1]["i"] == window.hi


def test_build_windows_max_sentences() -> None:
    sentences = [
        {"i": index, "s": index * 0.5, "e": index * 0.5 + 0.4, "t": "内容"}
        for index in range(1, 401)
    ]
    windows = build_windows(sentences, window_seconds=100000, max_sentences=150)
    assert [len(window.sentences) for window in windows] == [150, 150, 100]


def test_parse_ranges_with_fence_and_prose() -> None:
    text = (
        "先说明一下：\n```json\n"
        '{"ranges":[{"from":2,"to":4,"label":"chat","topic":"闲聊"}]}'
        "\n```\n以上。"
    )
    assert parse_ranges(text, 1, 10) == [
        {"from": 2, "to": 4, "label": "chat", "topic": "闲聊"}
    ]


def test_parse_ranges_clips_out_of_bounds() -> None:
    text = '{"ranges":[{"from":-5,"to":999,"label":"teach","topic":"超出"}]}'
    assert parse_ranges(text, 3, 8) == [
        {"from": 3, "to": 8, "label": "teach", "topic": "超出"}
    ]


def test_parse_ranges_invalid_label_becomes_teach() -> None:
    text = '{"ranges":[{"from":1,"to":2,"label":"广告","topic":"x"}]}'
    assert parse_ranges(text, 1, 5)[0]["label"] == "teach"


def test_parse_ranges_skips_missing_fields_and_bad_types() -> None:
    text = (
        '{"ranges":[{"from":1,"label":"chat"},'
        '{"to":3,"label":"chat"},'
        '{"from":true,"to":3,"label":"chat"},'
        '{"from":2,"to":3,"label":"tech","topic":"调试"}]}'
    )
    assert parse_ranges(text, 1, 5) == [
        {"from": 2, "to": 3, "label": "tech", "topic": "调试"}
    ]


def test_parse_ranges_truncates_topic_to_20_chars() -> None:
    topic = "一二三四五六七八九十一二三四五六七八九十超出部分"
    text = (
        '{"ranges":[{"from":1,"to":1,"label":"teach","topic":"'
        + topic
        + '"}]}'
    )
    assert parse_ranges(text, 1, 1)[0]["topic"] == topic[:20]


def test_parse_ranges_bad_output_returns_empty() -> None:
    assert parse_ranges("抱歉，我无法判断。", 1, 10) == []
    assert parse_ranges("```json\n{坏掉的 JSON}\n```", 1, 10) == []
    assert parse_ranges('{"ranges": "not-a-list"}', 1, 10) == []
    assert parse_ranges("", 1, 10) == []


def test_missing_ffmpeg_message_is_chinese(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("lecture_cutter.utils.shutil.which", lambda name: None)
    with pytest.raises(CutterError) as exc_info:
        require_ffmpeg()
    message = str(exc_info.value)
    assert "winget install Gyan.FFmpeg" in message
    assert "未找到 ffmpeg" in message


def test_load_env_file_does_not_override(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# 注释\n"
        "CUTTER_TEST_NEW=\"测试值\"\n"
        "CUTTER_TEST_EXISTING=from-file\n"
        "export CUTTER_TEST_EXPORT=ok\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("CUTTER_TEST_NEW", raising=False)
    monkeypatch.delenv("CUTTER_TEST_EXPORT", raising=False)
    monkeypatch.setenv("CUTTER_TEST_EXISTING", "from-env")

    load_env_file(env_file)

    assert os.environ["CUTTER_TEST_NEW"] == "测试值"
    assert os.environ["CUTTER_TEST_EXPORT"] == "ok"
    assert os.environ["CUTTER_TEST_EXISTING"] == "from-env"
