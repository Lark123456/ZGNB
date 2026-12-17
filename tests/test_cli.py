"""CLI 集成测试：文件顺序、批处理、参数校验、plan 缓存复用。"""

from __future__ import annotations

import json
import shutil

import pytest

from lecture_cutter.cli import main
from lecture_cutter.judge import JudgeCache, judge_cache_path
from lecture_cutter.timeline import load_or_build_timeline
from lecture_cutter.utils import atomic_write_json

requires_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="需要 ffmpeg 与 ffprobe 在 PATH 中",
)


@requires_ffmpeg
def test_cli_probe_prints_natural_order(make_video, tmp_path, capsys) -> None:
    scene = tmp_path / "自然排序"
    scene.mkdir()
    make_video(scene / "part10.mp4", seconds=1)
    make_video(scene / "part2.mp4", seconds=1)

    code = main(["analyze", str(scene), "--stages", "probe"])
    assert code == 0
    output = capsys.readouterr().out
    assert output.index("part2.mp4") < output.index("part10.mp4")

    timeline_data = json.loads(
        (scene / "_work" / "timeline.json").read_text(encoding="utf-8")
    )
    assert [item["name"] for item in timeline_data["files"]] == [
        "part2.mp4",
        "part10.mp4",
    ]


@requires_ffmpeg
def test_cli_batch_probe(make_video, tmp_path, capsys) -> None:
    root = tmp_path / "batch"
    for name in ("第10场", "第2场"):
        scene = root / name
        scene.mkdir(parents=True)
        make_video(scene / "part1.mp4", seconds=1)
    ignored = root / "_忽略"
    ignored.mkdir()
    make_video(ignored / "part1.mp4", seconds=1)

    code = main(["analyze", str(root), "--batch", "--stages", "probe"])
    assert code == 0
    assert (root / "第2场" / "_work" / "timeline.json").exists()
    assert (root / "第10场" / "_work" / "timeline.json").exists()
    assert not (ignored / "_work").exists()
    output = capsys.readouterr().out
    assert output.index("第2场") < output.index("第10场")


@requires_ffmpeg
def test_cli_batch_continues_after_scene_failure(
    make_video, tmp_path, capsys
) -> None:
    root = tmp_path / "batch-fail"
    good = root / "good"
    good.mkdir(parents=True)
    make_video(good / "part1.mp4", seconds=1)
    bad = root / "bad"
    bad.mkdir()
    (bad / "broken.mp4").write_bytes(b"not a video")

    code = main(["analyze", str(root), "--batch", "--stages", "probe"])
    assert code == 1
    assert (good / "_work" / "timeline.json").exists()
    captured = capsys.readouterr()
    assert "场次失败" in captured.err


def test_cli_requires_subject_for_judge(tmp_path, capsys) -> None:
    scene = tmp_path / "empty"
    scene.mkdir()
    code = main(["analyze", str(scene), "--stages", "judge"])
    assert code == 2
    assert "--subject" in capsys.readouterr().err


@requires_ffmpeg
def test_cli_cut_without_plan(make_video, tmp_path, capsys) -> None:
    scene = tmp_path / "no-plan"
    scene.mkdir()
    make_video(scene / "part1.mp4", seconds=1)

    code = main(["cut", str(scene)])
    assert code == 2
    assert "plan.json" in capsys.readouterr().err


@requires_ffmpeg
def test_cli_plan_only_uses_cache_without_llm(make_video, tmp_path) -> None:
    scene = tmp_path / "plan缓存"
    scene.mkdir()
    make_video(scene / "part1.mp4", seconds=8)
    work = scene / "_work"
    work.mkdir()
    timeline = load_or_build_timeline(scene, work)

    atomic_write_json(
        work / "transcript.json",
        {
            "version": 1,
            "total": timeline.total,
            "sentences": [{"i": 1, "s": 1.0, "e": 2.0, "t": "教学"}],
        },
    )
    model = "fake-model"
    subject = "测试缓存"
    cache = JudgeCache(
        judge_cache_path(work, model, subject, 240),
        model,
        subject,
        240,
    )
    cache.put(1, 1, [{"from": 1, "to": 1, "label": "teach", "topic": "缓存主题"}])

    before = (work / "transcript.json").stat().st_mtime_ns
    code = main(
        [
            "analyze",
            str(scene),
            "--stages",
            "plan",
            "--subject",
            subject,
            "--llm-model",
            model,
            "--no-activity",
            "--merge-gap",
            "0",
            "--min-len",
            "1",
            "--pad-before",
            "0",
            "--pad-after",
            "0",
        ]
    )
    assert code == 0
    assert (work / "transcript.json").stat().st_mtime_ns == before
    assert (work / "plan.json").exists()
    assert (work / "plan.txt").exists()
    assert (work / "removed.txt").exists()

    plan = json.loads((work / "plan.json").read_text(encoding="utf-8"))
    assert len(plan["ranges"]) == 1
    assert plan["ranges"][0]["topic"] == "缓存主题"
