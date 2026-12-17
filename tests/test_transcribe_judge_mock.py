"""转写与判断的 mock 测试：时间线合并、过滤、缓存、失败窗口重试。"""

from __future__ import annotations

from pathlib import Path

import pytest

from lecture_cutter.judge import (
    JudgeOptions,
    JudgeCache,
    judge_cache_path,
    judge_transcript,
    load_judge_labels,
)
from lecture_cutter.timeline import Timeline, TimelineFile
from lecture_cutter.transcribe import (
    TranscribeOptions,
    TranscriptSegment,
    filter_segments,
    run_transcription,
)


class FakeTranscriptionBackend:
    def __init__(self, outputs: dict[str, list[TranscriptSegment]]):
        self.outputs = outputs
        self.calls: list[str] = []

    def transcribe(self, media_path: Path, duration: float) -> list[TranscriptSegment]:
        self.calls.append(media_path.name)
        return list(self.outputs[media_path.name])


class ExplodingBackend:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def transcribe(self, media_path: Path, duration: float) -> list[TranscriptSegment]:
        self.calls.append(media_path.name)
        raise AssertionError("不应调用转写后端")


def _fake_timeline(tmp_path: Path) -> Timeline:
    first = tmp_path / "a.mp4"
    second = tmp_path / "b.mp4"
    first.write_bytes(b"a" * 128)
    second.write_bytes(b"b" * 256)
    return Timeline(
        total=20.0,
        files=[
            TimelineFile(str(first), "a.mp4", first.stat().st_size, 10.0, 0.0),
            TimelineFile(str(second), "b.mp4", second.stat().st_size, 10.0, 10.0),
        ],
    )


def test_filter_segments_rules() -> None:
    segments = [
        TranscriptSegment(0, 1, "请不吝点赞 订阅 转发"),
        TranscriptSegment(1, 2, "正常短句"),
        TranscriptSegment(2, 3, "正常短句"),
        TranscriptSegment(3, 4, "低置信度", no_speech_prob=0.9, avg_logprob=-2.0),
        TranscriptSegment(
            4,
            5,
            "这是一个足够长的正常句子，不应该被过滤掉，因为长度超过三十个字符。",
        ),
    ]
    filtered = filter_segments(segments)
    assert [item.t for item in filtered] == [
        "正常短句",
        "这是一个足够长的正常句子，不应该被过滤掉，因为长度超过三十个字符。",
    ]


def test_run_transcription_merges_offsets_and_caches(tmp_path: Path) -> None:
    timeline = _fake_timeline(tmp_path)
    work = tmp_path / "_work"
    options = TranscribeOptions(language="zh")
    backend = FakeTranscriptionBackend(
        {
            "a.mp4": [
                TranscriptSegment(1, 5, "第一句"),
                TranscriptSegment(9, 20, "跨文件尾"),
            ],
            "b.mp4": [TranscriptSegment(1, 3, "第二句")],
        }
    )

    sentences = run_transcription(timeline, work, options, backend=backend)

    assert backend.calls == ["a.mp4", "b.mp4"]
    assert sentences == [
        {"i": 1, "s": 1.0, "e": 5.0, "t": "第一句"},
        {"i": 2, "s": 9.0, "e": 10.0, "t": "跨文件尾"},
        {"i": 3, "s": 11.0, "e": 13.0, "t": "第二句"},
    ]
    assert (work / "transcript.json").exists()
    text = (work / "transcript.txt").read_text(encoding="utf-8").splitlines()
    assert text[0] == "[1] 0:00:01 第一句"
    assert len(list((work / "transcripts").glob("*.json"))) == 2

    exploding = ExplodingBackend()
    sentences_again = run_transcription(
        timeline, work, options, backend=exploding
    )
    assert exploding.calls == []
    assert sentences_again == sentences


def test_transcription_writes_cache_per_file_for_resume(tmp_path: Path) -> None:
    timeline = _fake_timeline(tmp_path)
    work = tmp_path / "_work"
    options = TranscribeOptions(language="zh")

    class InterruptOnSecond:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def transcribe(
            self, media_path: Path, duration: float
        ) -> list[TranscriptSegment]:
            self.calls.append(media_path.name)
            if media_path.name == "b.mp4":
                raise RuntimeError("模拟中断")
            return [TranscriptSegment(0, 1, "已完成的文件")]

    backend = InterruptOnSecond()
    with pytest.raises(RuntimeError):
        run_transcription(timeline, work, options, backend=backend)
    assert len(list((work / "transcripts").glob("*.json"))) == 1
    assert not (work / "transcript.json").exists()

    resumed = FakeTranscriptionBackend(
        {"b.mp4": [TranscriptSegment(0, 1, "第二个文件")]}
    )
    sentences = run_transcription(timeline, work, options, backend=resumed)
    assert resumed.calls == ["b.mp4"]
    assert [item["t"] for item in sentences] == ["已完成的文件", "第二个文件"]


class FakeLLM:
    def __init__(self, *, fail_first: bool = False, broken: bool = False):
        self.fail_first = fail_first
        self.broken = broken
        self.calls = 0

    def complete(self, system: str, user: str) -> str:
        self.calls += 1
        if self.fail_first and self.calls == 1:
            raise RuntimeError("模拟网络错误")
        if self.broken:
            return "抱歉，我无法完成判断。"
        section = user.split("【待标注】")[1].split("【下文】")[0]
        numbers = [
            int(line.split("]")[0].lstrip("["))
            for line in section.splitlines()
            if line.startswith("[")
        ]
        return (
            '```json\n{"ranges":[{"from":%d,"to":%d,'
            '"label":"teach","topic":"教学"}]}\n```'
            % (numbers[0], numbers[-1])
        )


def _judge_sentences() -> list[dict]:
    return [
        {
            "i": index,
            "s": index * 10.0,
            "e": index * 10.0 + 5.0,
            "t": "教学内容",
        }
        for index in range(1, 61)
    ]


def test_judge_cache_and_retry_failed_windows(tmp_path: Path) -> None:
    work = tmp_path / "work"
    sentences = _judge_sentences()
    options = JudgeOptions(model="fake-model", subject="测试科目", window=240, workers=2)

    first = FakeLLM(fail_first=True)
    first_result = judge_transcript(sentences, work, options, backend=first)
    assert first_result.total_windows == 3
    assert first_result.failed == 1

    cache_path = judge_cache_path(work, "fake-model", "测试科目", 240)
    assert cache_path.exists()
    cache_text = cache_path.read_text(encoding="utf-8")
    assert "api_key" not in cache_text.lower()
    assert "fake-model" in cache_text

    second = FakeLLM()
    second_result = judge_transcript(sentences, work, options, backend=second)
    assert second.calls == 1
    assert second_result.failed == 0
    assert set(second_result.labels) == {item["i"] for item in sentences}

    third = FakeLLM()
    third_result = judge_transcript(sentences, work, options, backend=third)
    assert third.calls == 0
    assert third_result.cached == 3
    assert load_judge_labels(work, options) == second_result.labels


def test_judge_does_not_cache_bad_output(tmp_path: Path) -> None:
    work = tmp_path / "work"
    sentences = _judge_sentences()
    options = JudgeOptions(model="fake-model", subject="坏输出", window=240, workers=2)

    result = judge_transcript(
        sentences, work, options, backend=FakeLLM(broken=True)
    )
    assert result.failed == 3
    assert result.labels == {}
    assert not judge_cache_path(work, "fake-model", "坏输出", 240).exists()
