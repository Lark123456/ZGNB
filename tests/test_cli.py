"""CLI 集成测试：文件顺序、批处理、参数校验、plan 缓存复用。"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from lecture_cutter.cli import find_scene_folders, main
from lecture_cutter.judge import JudgeCache, build_windows, judge_cache_path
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
    cache.put(
        build_windows(
            [{"i": 1, "s": 1.0, "e": 2.0, "t": "教学"}], window_seconds=240
        )[0],
        [{"from": 1, "to": 1, "label": "teach", "topic": "缓存主题"}],
    )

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


@requires_ffmpeg
def test_cli_plan_ignores_judgement_from_previous_transcript(
    make_video, tmp_path
) -> None:
    scene = tmp_path / "转写变更"
    scene.mkdir()
    make_video(scene / "part1.mp4", seconds=8)
    work = scene / "_work"
    timeline = load_or_build_timeline(scene, work)
    model = "fake-model"
    subject = "转写指纹"
    options_args = [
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

    def write_transcript(text: str) -> None:
        atomic_write_json(
            work / "transcript.json",
            {
                "version": 1,
                "total": timeline.total,
                "sentences": [{"i": 1, "s": 1.0, "e": 2.0, "t": text}],
            },
        )

    original = [{"i": 1, "s": 1.0, "e": 2.0, "t": "旧内容"}]
    write_transcript("旧内容")
    cache = JudgeCache(
        judge_cache_path(work, model, subject, 240), model, subject, 240
    )
    cache.put(
        build_windows(original, 240)[0],
        [{"from": 1, "to": 1, "label": "chat", "topic": "旧闲聊"}],
    )

    assert main(["analyze", str(scene), *options_args]) == 0
    old_plan = json.loads((work / "plan.json").read_text(encoding="utf-8"))
    assert old_plan["ranges"] == []

    write_transcript("重新转写后的新内容")
    assert main(["analyze", str(scene), *options_args]) == 0
    new_plan = json.loads((work / "plan.json").read_text(encoding="utf-8"))
    assert len(new_plan["ranges"]) == 1
    assert new_plan["ranges"][0]["topic"] == "未标注主题"


@requires_ffmpeg
def test_cli_relative_paths_for_analyze_cut_and_batch(
    make_video, tmp_path, monkeypatch
) -> None:
    scene = tmp_path / "相对场次"
    scene.mkdir()
    make_video(scene / "part1.mp4", seconds=8)
    monkeypatch.chdir(tmp_path)

    code = main(["analyze", "相对场次", "--stages", "probe"])
    assert code == 0
    assert (scene / "_work" / "timeline.json").exists()

    timeline = load_or_build_timeline(scene, scene / "_work")
    atomic_write_json(
        scene / "_work" / "plan.json",
        {
            "total": timeline.total,
            "kept": 4.0,
            "ranges": [
                {"s": 0.0, "e": 4.0, "topic": "相对路径", "demo": False}
            ],
        },
    )
    code = main(
        [
            "cut",
            "相对场次",
            "--encoder",
            "x264",
            "--out-dir",
            "relative-out",
        ]
    )
    assert code == 0
    assert (tmp_path / "relative-out" / "相对场次_condensed.mp4").exists()
    assert (tmp_path / "relative-out" / "相对场次_condensed_index.txt").exists()

    batch_root = tmp_path / "batch-root"
    batch_scene = batch_root / "场次A"
    batch_scene.mkdir(parents=True)
    (batch_scene / "part1.mp4").write_bytes(b"placeholder")
    folders = find_scene_folders(Path("batch-root"))
    assert folders == [batch_scene.resolve()]
    assert all(folder.is_absolute() for folder in folders)


@requires_ffmpeg
def test_cli_cut_after_scene_moved_refreshes_cached_paths(
    make_video, tmp_path
) -> None:
    original = tmp_path / "before" / "原场次"
    original.mkdir(parents=True)
    video = original / "part1.mp4"
    make_video(video, seconds=8)
    work = original / "_work"
    timeline = load_or_build_timeline(original, work)
    atomic_write_json(
        work / "plan.json",
        {
            "total": timeline.total,
            "kept": 4.0,
            "ranges": [{"s": 0.0, "e": 4.0, "topic": "移动后剪辑", "demo": False}],
        },
    )
    old_cached_path = timeline.files[0].path

    moved = tmp_path / "after" / "新盘符目录" / "移动后的场次"
    moved.parent.mkdir(parents=True)
    shutil.move(str(original), str(moved))
    assert not Path(old_cached_path).exists()

    code = main(["cut", str(moved), "--encoder", "x264"])

    assert code == 0
    assert (moved / "_work" / "移动后的场次_condensed.mp4").exists()
    cached = json.loads((moved / "_work" / "timeline.json").read_text(encoding="utf-8"))
    assert cached["files"][0]["path"] == str((moved / "part1.mp4").resolve())
    assert cached["files"][0]["path"] != old_cached_path


@requires_ffmpeg
def test_cli_work_dir_root_for_analyze_and_cut(
    make_video, tmp_path, monkeypatch
) -> None:
    scene = tmp_path / "外部缓存场次"
    scene.mkdir()
    make_video(scene / "part1.mp4", seconds=8)
    monkeypatch.chdir(tmp_path)

    assert main(
        [
            "analyze",
            str(scene),
            "--stages",
            "probe",
            "--work-dir",
            "cache-root",
        ]
    ) == 0
    scene_work = tmp_path / "cache-root" / scene.name
    assert (scene_work / "timeline.json").exists()
    assert not (scene / "_work").exists()

    timeline = load_or_build_timeline(scene, scene_work)
    atomic_write_json(
        scene_work / "plan.json",
        {
            "total": timeline.total,
            "kept": 4.0,
            "ranges": [{"s": 0.0, "e": 4.0, "topic": "外部缓存", "demo": False}],
        },
    )

    assert main(
        [
            "cut",
            str(scene),
            "--encoder",
            "x264",
            "--work-dir",
            "cache-root",
            "--out-dir",
            "finished",
        ]
    ) == 0
    assert (tmp_path / "finished" / f"{scene.name}_condensed.mp4").exists()
    assert (scene_work / "clips").is_dir()
    assert (scene_work / "concat.txt").exists()
    assert (scene_work / "chapters.ffmeta").exists()
    assert not (scene / "_work").exists()


@requires_ffmpeg
def test_cli_batch_work_dir_is_per_scene(make_video, tmp_path) -> None:
    root = tmp_path / "batch"
    for name in ("场次A", "场次B"):
        scene = root / name
        scene.mkdir(parents=True)
        make_video(scene / "part1.mp4", seconds=1)
    work_root = tmp_path / "batch-work"

    code = main(
        [
            "analyze",
            str(root),
            "--batch",
            "--stages",
            "probe",
            "--work-dir",
            str(work_root),
        ]
    )

    assert code == 0
    for name in ("场次A", "场次B"):
        assert (work_root / name / "timeline.json").exists()
        assert not (root / name / "_work").exists()


@requires_ffmpeg
def test_cli_clean_clips_removes_only_clip_directory(make_video, tmp_path) -> None:
    scene = tmp_path / "清理切片"
    scene.mkdir()
    make_video(scene / "part1.mp4", seconds=8)
    work = scene / "_work"
    timeline = load_or_build_timeline(scene, work)
    atomic_write_json(
        work / "plan.json",
        {
            "total": timeline.total,
            "kept": 4.0,
            "ranges": [{"s": 0.0, "e": 4.0, "topic": "清理测试", "demo": False}],
        },
    )

    code = main(
        ["cut", str(scene), "--encoder", "x264", "--clean-clips"]
    )

    assert code == 0
    assert not (work / "clips").exists()
    assert (work / f"{scene.name}_condensed.mp4").exists()
    assert (work / f"{scene.name}_condensed_index.txt").exists()
    assert (work / "concat.txt").exists()
    assert (work / "chapters.ffmeta").exists()
    assert (work / "plan.json").exists()
