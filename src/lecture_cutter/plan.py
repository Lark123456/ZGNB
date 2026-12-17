"""剪辑清单：标签合并、沉默演示保护、余量与剔除报告。"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from .timeline import Timeline, format_mapping
from .utils import (
    CutterError,
    atomic_write_json,
    atomic_write_text,
    format_duration_cn,
    format_hms,
    info,
    unique_preserve,
    warn,
)

SPARSE_BLOCK_SECONDS = 120.0


@dataclass
class PlanOptions:
    merge_gap: float = 90.0
    min_len: float = 60.0
    pad_before: float = 6.0
    pad_after: float = 8.0
    max_internal_gap: float = 120.0
    activity: bool = True
    sparse_cpm: float = 60.0
    activity_min_span: float = 90.0
    activity_min: float = 0.35
    activity_crop: str | None = None


@dataclass
class Segment:
    s: float
    e: float
    topics: list[str] = field(default_factory=list)
    demo: bool = False


@dataclass
class PlanStats:
    unlabeled: int = 0
    teach_segments: int = 0
    demo_candidates: int = 0
    demo_segments: int = 0
    dropped_short: int = 0


@dataclass
class PlanResult:
    plan: dict[str, Any]
    removed: list[dict[str, Any]]
    stats: PlanStats


def merge_spans(
    spans: Sequence[tuple[float, float]], gap: float
) -> list[tuple[float, float]]:
    """按起点排序，合并间隔不超过 gap 的区间。"""
    merged: list[tuple[float, float]] = []
    for start, end in sorted((float(s), float(e)) for s, e in spans):
        if end <= start:
            continue
        if merged and start - merged[-1][1] <= gap:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def complement_spans(
    spans: Sequence[tuple[float, float]], total: float
) -> list[tuple[float, float]]:
    """求 [0, total] 内不属于任何区间的部分。"""
    result: list[tuple[float, float]] = []
    cursor = 0.0
    for start, end in sorted((float(s), float(e)) for s, e in spans):
        start = max(0.0, min(total, start))
        end = max(0.0, min(total, end))
        if end <= cursor:
            continue
        if start > cursor:
            result.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < total:
        result.append((cursor, total))
    return result


def _topic_of(item: dict[str, Any]) -> str:
    return str(item.get("topic", "")).strip()


def _teach_segments(
    labelled: list[dict[str, Any]], max_internal_gap: float
) -> list[Segment]:
    segments: list[Segment] = []
    current: Segment | None = None
    for item in labelled:
        if item["label"] != "teach":
            if current is not None:
                current.topics = unique_preserve(current.topics)
                segments.append(current)
                current = None
            continue
        start = float(item["s"])
        end = float(item["e"])
        if end <= start:
            continue
        topic = _topic_of(item)
        if current is not None and start - current.e <= max_internal_gap:
            current.e = max(current.e, end)
            if topic:
                current.topics.append(topic)
        else:
            if current is not None:
                current.topics = unique_preserve(current.topics)
                segments.append(current)
            current = Segment(
                s=start,
                e=end,
                topics=[topic] if topic else [],
            )
    if current is not None:
        current.topics = unique_preserve(current.topics)
        segments.append(current)
    return segments


def _sparse_candidates(
    labelled: list[dict[str, Any]],
    outside: list[tuple[float, float]],
    options: PlanOptions,
) -> list[tuple[float, float]]:
    """在保留段之外的区域找「几乎没说话」且足够长的候选演示区间。"""
    mid_times: list[float] = []
    prefix_chars: list[int] = [0]
    for item in sorted(
        labelled, key=lambda entry: (float(entry["s"]) + float(entry["e"])) / 2
    ):
        mid_times.append((float(item["s"]) + float(item["e"])) / 2)
        prefix_chars.append(prefix_chars[-1] + len(str(item.get("t", ""))))

    candidates: list[tuple[float, float]] = []
    for span_start, span_end in outside:
        blocks: list[tuple[float, float, bool]] = []
        position = span_start
        while position < span_end - 1e-6:
            block_end = min(position + SPARSE_BLOCK_SECONDS, span_end)
            length = block_end - position
            if length <= 0:
                break
            left = bisect.bisect_left(mid_times, position)
            right = bisect.bisect_left(mid_times, block_end)
            chars = prefix_chars[right] - prefix_chars[left]
            cpm = chars / (length / 60.0)
            blocks.append((position, block_end, cpm < options.sparse_cpm))
            position = block_end

        run_start: float | None = None
        run_end = 0.0
        for block_start, block_end, sparse in blocks:
            if sparse:
                if run_start is None:
                    run_start = block_start
                run_end = block_end
            else:
                if run_start is not None:
                    if run_end - run_start >= options.activity_min_span:
                        candidates.append((run_start, run_end))
                    run_start = None
        if run_start is not None:
            if run_end - run_start >= options.activity_min_span:
                candidates.append((run_start, run_end))
    return candidates


def _demo_segments(
    candidates: list[tuple[float, float]],
    options: PlanOptions,
    activity_fn: Callable[[float, float], float | None],
) -> list[Segment]:
    demos: list[Segment] = []
    for start, end in candidates:
        try:
            activity = activity_fn(start, end)
        except CutterError as exc:
            warn(
                f"[演示候选] {format_hms(start)}-{format_hms(end)} "
                f"活跃度计算失败，按丢弃处理。\n{exc}"
            )
            continue
        if activity is None:
            info(
                f"[演示候选] {format_hms(start)}-{format_hms(end)} "
                "关键帧样本不足，丢弃。"
            )
            continue
        keep = activity >= options.activity_min
        info(
            f"[演示候选] {format_hms(start)}-{format_hms(end)} "
            f"画面活跃度 {activity:.2f}（阈值 {options.activity_min:.2f}，"
            f"{'保留' if keep else '丢弃'}）"
        )
        if keep:
            demos.append(
                Segment(
                    s=start,
                    e=end,
                    topics=[
                        f"（操作演示，几乎无讲解，画面活跃度 {activity:.2f}）"
                    ],
                    demo=True,
                )
            )
    return demos


def _merge_segments(segments: list[Segment], gap: float) -> list[Segment]:
    merged: list[Segment] = []
    for segment in sorted(segments, key=lambda item: (item.s, item.e)):
        if segment.e <= segment.s:
            continue
        if merged and segment.s - merged[-1].e <= gap:
            merged[-1].e = max(merged[-1].e, segment.e)
            merged[-1].topics.extend(segment.topics)
            merged[-1].demo = merged[-1].demo and segment.demo
        else:
            merged.append(
                Segment(
                    s=segment.s,
                    e=segment.e,
                    topics=list(segment.topics),
                    demo=segment.demo,
                )
            )
    for segment in merged:
        segment.topics = unique_preserve(segment.topics)
    return merged


def _pad_and_merge(
    segments: list[Segment], total: float, options: PlanOptions
) -> list[Segment]:
    padded: list[Segment] = []
    for segment in segments:
        start = max(0.0, segment.s - options.pad_before)
        end = min(total, segment.e + options.pad_after)
        if end <= start:
            continue
        if padded and start <= padded[-1].e + 1e-6:
            padded[-1].e = max(padded[-1].e, end)
            padded[-1].topics.extend(segment.topics)
            padded[-1].demo = padded[-1].demo and segment.demo
        else:
            padded.append(
                Segment(
                    s=start,
                    e=end,
                    topics=list(segment.topics),
                    demo=segment.demo,
                )
            )
    for segment in padded:
        segment.topics = unique_preserve(segment.topics)
    return padded


def _removed_entries(
    ranges: list[dict[str, Any]],
    labelled: list[dict[str, Any]],
    total: float,
) -> list[dict[str, Any]]:
    outside = complement_spans(
        [(float(item["s"]), float(item["e"])) for item in ranges], total
    )
    entries: list[dict[str, Any]] = []
    for start, end in outside:
        if end - start < 30.0:
            continue
        inside = [
            item
            for item in labelled
            if start <= (float(item["s"]) + float(item["e"])) / 2 < end
        ]
        if not inside:
            summary = "(无语音)"
        elif all(item["label"] == "teach" for item in inside):
            summary = "教学片段(过短被舍)"
        else:
            summaries: list[str] = []
            seen: set[str] = set()
            for item in inside:
                topic = _topic_of(item)
                text = (
                    f"{item['label']}:{topic}" if topic else str(item["label"])
                )
                if text not in seen:
                    seen.add(text)
                    summaries.append(text)
                if len(summaries) >= 4:
                    break
            summary = "；".join(summaries)
        entries.append({"s": start, "e": end, "summary": summary})
    return entries


def build_plan(
    sentences: list[dict[str, Any]],
    labels: dict[int, dict[str, str]],
    total: float,
    options: PlanOptions,
    activity_fn: Callable[[float, float], float | None] | None = None,
) -> PlanResult:
    labelled: list[dict[str, Any]] = []
    unlabeled = 0
    for sentence in sentences:
        index = int(sentence["i"])
        judgement = labels.get(index)
        if judgement is None:
            unlabeled += 1
        labelled.append(
            {
                "i": index,
                "s": float(sentence["s"]),
                "e": float(sentence["e"]),
                "t": str(sentence.get("t", "")),
                "label": (
                    str(judgement.get("label", "teach"))
                    if judgement is not None
                    else "teach"
                ),
                "topic": (
                    str(judgement.get("topic", ""))
                    if judgement is not None
                    else ""
                ),
            }
        )

    if unlabeled:
        warn(
            f"[清单] 有 {unlabeled} 句没有被判断窗口覆盖，按 teach 保守保留。"
        )

    teach = _teach_segments(labelled, options.max_internal_gap)
    selected = list(teach)
    demo_candidates: list[tuple[float, float]] = []
    demos: list[Segment] = []

    if options.activity and activity_fn is not None:
        outside = complement_spans(
            [(segment.s, segment.e) for segment in teach], total
        )
        demo_candidates = _sparse_candidates(labelled, outside, options)
        if demo_candidates:
            info(
                f"[清单] 发现 {len(demo_candidates)} 个几乎无讲解的长候选，"
                "正在计算画面活跃度……"
            )
        demos = _demo_segments(demo_candidates, options, activity_fn)
        selected.extend(demos)

    merged = _merge_segments(selected, options.merge_gap)
    kept_segments = [
        segment for segment in merged if segment.e - segment.s >= options.min_len
    ]
    dropped_short = len(merged) - len(kept_segments)
    final_segments = _pad_and_merge(kept_segments, total, options)

    ranges: list[dict[str, Any]] = []
    kept_seconds = 0.0
    for segment in final_segments:
        start = round(max(0.0, segment.s), 3)
        end = round(min(total, segment.e), 3)
        if end <= start:
            continue
        kept_seconds += end - start
        ranges.append(
            {
                "s": start,
                "e": end,
                "topic": " / ".join(segment.topics) or "未标注主题",
                "demo": bool(segment.demo),
            }
        )

    plan = {
        "total": round(float(total), 3),
        "kept": round(kept_seconds, 3),
        "ranges": ranges,
    }
    removed = _removed_entries(ranges, labelled, total)
    stats = PlanStats(
        unlabeled=unlabeled,
        teach_segments=len(teach),
        demo_candidates=len(demo_candidates),
        demo_segments=len(demos),
        dropped_short=dropped_short,
    )
    return PlanResult(plan=plan, removed=removed, stats=stats)


def render_plan_text(plan: dict[str, Any], timeline: Timeline) -> str:
    total = float(plan.get("total", 0.0))
    kept = float(plan.get("kept", 0.0))
    ranges = plan.get("ranges") or []
    ratio = (kept / total * 100.0) if total > 0 else 0.0
    lines = [
        f"总时长：{format_hms(total)}（{total:.1f} 秒）",
        f"保留时长：{format_hms(kept)}（{kept:.1f} 秒），占比 {ratio:.1f}%",
        f"保留段数：{len(ranges)}",
        "=" * 72,
    ]
    for index, item in enumerate(ranges, start=1):
        start = float(item["s"])
        end = float(item["e"])
        mapping = format_mapping(timeline, start, end) or "（无对应文件片段）"
        lines.extend(
            [
                f"[{index}] {format_hms(start)} - {format_hms(end)}"
                f"（{format_duration_cn(end - start)}）",
                f"    原片：{mapping}",
                f"    主题：{item.get('topic', '')}",
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def render_removed_text(
    removed: list[dict[str, Any]],
    plan: dict[str, Any],
    timeline: Timeline,
) -> str:
    total = float(plan.get("total", 0.0))
    kept = float(plan.get("kept", 0.0))
    lines = [
        f"总时长：{format_hms(total)}，保留 {format_hms(kept)}，"
        f"剔除 {format_hms(max(0.0, total - kept))}",
        f"共 {len(removed)} 个 ≥30 秒的剔除片段（按时间顺序）：",
        "=" * 72,
    ]
    for index, item in enumerate(removed, start=1):
        start = float(item["s"])
        end = float(item["e"])
        mapping = format_mapping(timeline, start, end) or "（无对应文件片段）"
        lines.extend(
            [
                f"[{index}] {format_hms(start)} - {format_hms(end)}"
                f"（{format_duration_cn(end - start)}）",
                f"    原片：{mapping}",
                f"    概括：{item.get('summary', '')}",
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def write_plan_outputs(
    work_dir: Path,
    plan: dict[str, Any],
    removed: list[dict[str, Any]],
    timeline: Timeline,
) -> None:
    work_dir = Path(work_dir)
    atomic_write_json(work_dir / "plan.json", plan)
    atomic_write_text(work_dir / "plan.txt", render_plan_text(plan, timeline))
    atomic_write_text(work_dir / "removed.txt", render_removed_text(removed, plan, timeline))
