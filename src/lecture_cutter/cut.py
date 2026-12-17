"""按清单切片、拼接、写入章节与对照表。"""

from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .timeline import Timeline, split_by_files
from .utils import (
    CutterError,
    atomic_write_text,
    ff_escape,
    format_hms,
    info,
    probe_duration,
    run_ffmpeg,
    sha1_text,
    warn,
)

ENCODERS = ("nvenc", "x264", "copy")


@dataclass
class CutOptions:
    encoder: str = "nvenc"
    cq: int = 23
    out_dir: Path | None = None
    work_dir: Path | None = None
    clean_clips: bool = False


@dataclass
class Clip:
    source_name: str
    file_start: float
    file_end: float
    path: Path
    duration: float


@dataclass
class CutSegment:
    s: float
    e: float
    topic: str
    condensed_start: float
    condensed_end: float
    clips: list[Clip] = field(default_factory=list)


@dataclass
class CutResult:
    output: Path
    index_file: Path
    segments: list[CutSegment]
    duration: float


def encoder_args(encoder: str, cq: int) -> list[str]:
    if encoder == "nvenc":
        return [
            "-c:v",
            "h264_nvenc",
            "-preset",
            "p5",
            "-rc",
            "vbr",
            "-cq",
            str(cq),
            "-b:v",
            "0",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
        ]
    if encoder == "x264":
        return [
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            str(cq),
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
        ]
    if encoder == "copy":
        return ["-c", "copy", "-avoid_negative_ts", "make_zero"]
    raise CutterError(
        f"未知编码方式：{encoder}\n可选值：{', '.join(ENCODERS)}"
    )


def _clip_suffix(encoder: str) -> str:
    return ".mkv" if encoder == "copy" else ".mp4"


def _ensure_clip(
    source: Path,
    source_name: str,
    file_start: float,
    file_end: float,
    clips_dir: Path,
    options: CutOptions,
) -> Clip:
    clips_dir.mkdir(parents=True, exist_ok=True)
    suffix = _clip_suffix(options.encoder)
    key = sha1_text(
        f"{source.resolve()}|{file_start:.3f}|{file_end:.3f}|"
        f"{options.encoder}|{options.cq}"
    )[:16]
    final_path = clips_dir / f"{key}{suffix}"

    if final_path.exists() and final_path.stat().st_size > 0:
        try:
            duration = probe_duration(final_path)
            return Clip(
                source_name=source_name,
                file_start=file_start,
                file_end=file_end,
                path=final_path,
                duration=duration,
            )
        except CutterError:
            warn(f"已有切片无法读取，将重新生成：{final_path.name}")

    temp_path = clips_dir / f".{key}.part{suffix}"
    command = [
        "-v",
        "error",
        "-y",
        "-ss",
        f"{file_start:.3f}",
        "-i",
        str(source),
        "-t",
        f"{file_end - file_start:.3f}",
        "-map",
        "0:v:0",
        "-map",
        "0:a:0?",
        *encoder_args(options.encoder, options.cq),
        str(temp_path),
    ]
    try:
        run_ffmpeg(command)
    except CutterError as exc:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass
        if options.encoder == "nvenc":
            raise CutterError(
                "NVENC 编码失败。若显卡或驱动不支持 NVENC，"
                "请改用软件编码：--encoder x264\n\n" + str(exc)
            ) from exc
        raise

    if not temp_path.exists() or temp_path.stat().st_size == 0:
        raise CutterError(
            f"切片没有生成有效文件：{source_name} "
            f"{format_hms(file_start)}-{format_hms(file_end)}"
        )
    os.replace(temp_path, final_path)
    duration = probe_duration(final_path)
    return Clip(
        source_name=source_name,
        file_start=file_start,
        file_end=file_end,
        path=final_path,
        duration=duration,
    )


def _concat_escape(path: str) -> str:
    return path.replace("'", "'\\''")


def _display_topic(topic: str) -> str:
    """章节和对照表最多展示 3 个主题；完整主题仍保留在 plan 中。"""
    text = str(topic or "").strip() or "未标注主题"
    parts = [part.strip() for part in text.split(" / ") if part.strip()]
    if len(parts) > 3:
        return " / ".join(parts[:3]) + "…"
    return text


_CONCAT_PARAMETER_MARKERS = (
    "resolution",
    "dimension",
    "width",
    "height",
    "pixel format",
    "pix_fmt",
    "sample rate",
    "channel layout",
    "channels",
    "codec parameters",
    "codec_type",
    "time base",
    "timebase",
    "frame rate",
    "r_frame_rate",
    "avg_frame_rate",
    "帧率",
    "分辨率",
    "像素格式",
    "采样率",
    "声道",
    "编码器参数",
    "时间基",
)

_CONCAT_MISMATCH_MARKERS = (
    "mismatch",
    "mismatched",
    "differ",
    "different",
    "not match",
    "doesn't match",
    "don't match",
    "inconsistent",
    "changed",
    "changing",
    "不一致",
    "不匹配",
    "不同",
    "变化",
)


def _concat_failure_advice(error_text: str) -> str:
    marker = "--- 错误输出末尾 1500 字符 ---\n"
    ffmpeg_stderr = error_text.split(marker, 1)[1] if marker in error_text else error_text
    for line in ffmpeg_stderr.splitlines():
        lowered = line.lower()
        parameter_related = any(
            term in lowered for term in _CONCAT_PARAMETER_MARKERS
        ) or re.search(r"\b\d{2,5}x\d{2,5}\b", lowered)
        if parameter_related and any(
            term in lowered for term in _CONCAT_MISMATCH_MARKERS
        ):
            return (
                "拼接失败：ffmpeg 输出显示各分段的媒体参数可能不一致。\n"
                "可以尝试改用 --encoder x264 重新编码，"
                "或检查各分段视频是否来自同一场直播。"
            )
    return ""


def _build_index_text(
    output_name: str,
    segments: list[CutSegment],
    duration: float,
    timeline: Timeline,
) -> str:
    lines = [
        f"浓缩版：{output_name}",
        f"总时长：{format_hms(duration)}",
        f"分段数：{len(segments)}",
        "=" * 72,
    ]
    for index, segment in enumerate(segments, start=1):
        pieces = split_by_files(timeline, segment.s, segment.e)
        mapping = " + ".join(
            f"{timeline.files[file_index].name} @ "
            f"{format_hms(file_start)}-{format_hms(file_end)}"
            for file_index, file_start, file_end in pieces
        )
        lines.append(
            f"[{index}] {format_hms(segment.condensed_start)}-"
            f"{format_hms(segment.condensed_end)} <- "
            f"整场 {format_hms(segment.s)}-{format_hms(segment.e)}"
            f"（{mapping}） {_display_topic(segment.topic)}"
        )
    return "\n".join(lines) + "\n"


def run_cut(
    scene_dir: Path,
    timeline: Timeline,
    plan: dict[str, Any],
    options: CutOptions,
) -> CutResult:
    scene_dir = Path(scene_dir)
    work_dir = Path(options.work_dir) if options.work_dir else scene_dir / "_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    if options.encoder not in ENCODERS:
        raise CutterError(
            f"未知编码方式：{options.encoder}\n可选值：{', '.join(ENCODERS)}"
        )

    ranges = plan.get("ranges")
    if not isinstance(ranges, list) or not ranges:
        raise CutterError(
            "剪辑清单 plan.json 为空。\n"
            "请先运行 analyze 生成有效的剪辑清单。"
        )

    plan_total = float(plan.get("total", 0.0))
    if abs(plan_total - timeline.total) >= 2.0:
        raise CutterError(
            "plan.json 的总时长与当前视频总时长不一致"
            f"（计划 {plan_total:.1f} 秒，当前 {timeline.total:.1f} 秒）。\n"
            "视频文件可能发生了变化，请重新运行 analyze。"
        )

    clips_dir = work_dir / "clips"
    clip_count = 0
    for item in ranges:
        clip_count += len(
            split_by_files(timeline, float(item["s"]), float(item["e"]))
        )
    info(
        f"[剪辑] 共 {len(ranges)} 段，预计拆成 {clip_count} 个切片，"
        f"编码方式 {options.encoder}（cq={options.cq}）。"
    )

    segments: list[CutSegment] = []
    generated = 0
    for range_index, item in enumerate(ranges, start=1):
        start = float(item["s"])
        end = float(item["e"])
        pieces = split_by_files(timeline, start, end)
        if not pieces:
            warn(
                f"[剪辑] 第 {range_index} 段 {format_hms(start)}-"
                f"{format_hms(end)} 没有可用的文件片段，已跳过。"
            )
            continue

        clips: list[Clip] = []
        for file_index, file_start, file_end in pieces:
            file_item = timeline.files[file_index]
            clip = _ensure_clip(
                Path(file_item.path),
                file_item.name,
                file_start,
                file_end,
                clips_dir,
                options,
            )
            clips.append(clip)
            generated += 1

        segment_duration = sum(clip.duration for clip in clips)
        if segment_duration <= 0:
            warn(f"[剪辑] 第 {range_index} 段切片时长为 0，已跳过。")
            continue
        segments.append(
            CutSegment(
                s=start,
                e=end,
                topic=str(item.get("topic", "") or "未标注主题"),
                condensed_start=0.0,
                condensed_end=0.0,
                clips=clips,
            )
        )

    if not segments:
        raise CutterError(
            "没有任何可用的剪辑片段。\n"
            "请检查视频文件是否可读，或重新运行 analyze。"
        )

    cursor = 0.0
    for segment in segments:
        length = sum(clip.duration for clip in segment.clips)
        segment.condensed_start = cursor
        segment.condensed_end = cursor + length
        cursor += length
    condensed_total = cursor

    concat_lines: list[str] = []
    for segment in segments:
        for clip in segment.clips:
            relative = clip.path.relative_to(work_dir).as_posix()
            concat_lines.append(f"file '{_concat_escape(relative)}'")
    concat_path = work_dir / "concat.txt"
    atomic_write_text(concat_path, "\n".join(concat_lines) + "\n")

    chapter_lines = [";FFMETADATA1"]
    for segment in segments:
        start_ms = int(round(segment.condensed_start * 1000))
        end_ms = max(start_ms + 1, int(round(segment.condensed_end * 1000)))
        title = ff_escape(
            f"{format_hms(segment.s)}-{format_hms(segment.e)} "
            f"{_display_topic(segment.topic)}"
        )
        chapter_lines.extend(
            [
                "[CHAPTER]",
                "TIMEBASE=1/1000",
                f"START={start_ms}",
                f"END={end_ms}",
                f"title={title}",
            ]
        )
    chapters_path = work_dir / "chapters.ffmeta"
    atomic_write_text(chapters_path, "\n".join(chapter_lines) + "\n")

    out_dir = Path(options.out_dir) if options.out_dir else work_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{scene_dir.name}_condensed"
    output_path = out_dir / f"{stem}.mp4"
    temp_output = out_dir / f".{stem}.part.mp4"

    info(
        f"[剪辑] 正在拼接 {len(segments)} 段，"
        f"预计浓缩版时长 {format_hms(condensed_total)}……"
    )
    try:
        run_ffmpeg(
            [
                "-v",
                "error",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                "concat.txt",
                "-i",
                "chapters.ffmeta",
                "-map",
                "0",
                "-map_metadata",
                "1",
                "-map_chapters",
                "1",
                "-c",
                "copy",
                str(temp_output),
            ],
            cwd=work_dir,
        )
    except CutterError as exc:
        if temp_output.exists():
            try:
                temp_output.unlink()
            except OSError:
                pass
        original_error = str(exc)
        advice = _concat_failure_advice(original_error)
        message = original_error
        if advice:
            message = f"{original_error}\n\n{advice}"
        raise CutterError(message) from exc

    if not temp_output.exists() or temp_output.stat().st_size == 0:
        raise CutterError("拼接完成但没有生成有效的 MP4 文件。")
    os.replace(temp_output, output_path)
    actual_duration = probe_duration(output_path)

    index_path = out_dir / f"{stem}_index.txt"
    atomic_write_text(
        index_path,
        _build_index_text(output_path.name, segments, actual_duration, timeline),
    )

    duration_difference = abs(actual_duration - condensed_total)
    duration_tolerance = max(2.0, float(len(segments)))
    duration_ok = duration_difference <= duration_tolerance
    if options.clean_clips and clips_dir.exists():
        if not duration_ok:
            warn(
                "[剪辑] 成片时长与预计值差异较大，保留切片目录以便排查："
                f"实际 {actual_duration:.3f} 秒，预计 {condensed_total:.3f} 秒，"
                f"容差 {duration_tolerance:.3f} 秒。"
            )
        else:
            try:
                shutil.rmtree(clips_dir)
                info(f"[剪辑] 已清理切片目录：{clips_dir}")
            except OSError as exc:
                warn(f"[剪辑] 成片已完成，但清理切片目录失败：{clips_dir}\n{exc}")

    info(f"[剪辑] 完成：{output_path}")
    info(f"[剪辑] 对照表：{index_path}")
    info(
        f"[剪辑] 浓缩版时长 {format_hms(actual_duration)}，"
        f"共 {len(segments)} 段、{generated} 个切片。"
    )
    return CutResult(
        output=output_path,
        index_file=index_path,
        segments=segments,
        duration=actual_duration,
    )
