"""命令行入口：analyze / cut、批处理、阶段控制与中文错误提示。"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from .activity import ActivityCache, compute_span_activity
from .cut import ENCODERS, CutOptions, run_cut
from .judge import (
    JudgeOptions,
    judge_cache_exists,
    judge_transcript,
    load_judge_labels,
    resolve_llm_model,
)
from .plan import PlanOptions, build_plan, write_plan_outputs
from .timeline import (
    VIDEO_EXTENSIONS,
    load_or_build_timeline,
)
from .transcribe import (
    DEFAULT_WHISPER_MODEL,
    TranscribeOptions,
    load_transcript,
    run_transcription,
)
from .utils import (
    CutterError,
    ensure_media_tools,
    error,
    info,
    load_env_file,
    natural_sort_key,
    read_json,
    setup_console,
    warn,
)

STAGES = ("probe", "transcribe", "judge", "plan")
DEFAULT_STAGES = "probe,transcribe,judge,plan"


class ChineseArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # type: ignore[override]
        raise CutterError(
            f"参数错误：{message}\n"
            "运行 python -m lecture_cutter --help 查看完整用法。"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = ChineseArgumentParser(
        prog="python -m lecture_cutter",
        description="直播录像「教学内容」自动提取与剪辑工具（Windows / ffmpeg）",
    )
    subparsers = parser.add_subparsers(
        dest="command", required=True, metavar="{analyze,cut}"
    )

    analyze = subparsers.add_parser(
        "analyze",
        help="分析场次并生成剪辑清单",
        description="转写、判断、生成剪辑清单（plan.json / plan.txt / removed.txt）。",
    )
    analyze.add_argument("folder", help="场次文件夹；配合 --batch 时是根目录")
    analyze.add_argument(
        "--batch",
        action="store_true",
        help="批处理：根目录下每个含视频的子文件夹视为一个场次（忽略 _ 开头）",
    )
    analyze.add_argument("--subject", default=None, help="这个系列直播教的内容")
    analyze.add_argument(
        "--stages",
        default=DEFAULT_STAGES,
        help=f"要执行的阶段，逗号分隔，默认 {DEFAULT_STAGES}",
    )
    analyze.add_argument(
        "--work-dir",
        default=None,
        help="工作缓存根目录；实际使用 <根目录>/<场次名>，默认 <场次>/_work",
    )

    transcribe_group = analyze.add_argument_group("转写")
    transcribe_group.add_argument(
        "--language", default="zh", help="语言代码，默认 zh；auto 表示自动检测"
    )
    transcribe_group.add_argument(
        "--prompt", default=None, help="术语表/初始提示词（会覆盖默认普通话提示）"
    )
    transcribe_group.add_argument(
        "--whisper-model", default=DEFAULT_WHISPER_MODEL, help="faster-whisper 模型名"
    )
    transcribe_group.add_argument(
        "--device", default="cuda", choices=["cuda", "cpu", "auto"], help="转写设备"
    )
    transcribe_group.add_argument(
        "--compute-type",
        default="int8_float16",
        help="计算精度，CUDA 默认 int8_float16；CPU 会强制 int8",
    )
    transcribe_group.add_argument(
        "--beam", type=int, default=1, help="beam_size，默认 1"
    )

    judge_group = analyze.add_argument_group("判断")
    judge_group.add_argument(
        "--llm-model", default=None, help="大模型名；也可用环境变量 CUTTER_MODEL"
    )
    judge_group.add_argument(
        "--llm-base-url",
        default=None,
        help="使用 OpenAI 兼容接口时填写 base_url（此时需要 CUTTER_API_KEY/OPENAI_API_KEY）",
    )
    judge_group.add_argument(
        "--window", type=int, default=240, help="判断窗口秒数，默认 240"
    )
    judge_group.add_argument(
        "--workers", type=int, default=4, help="并发请求数，默认 4"
    )

    plan_group = analyze.add_argument_group("清单")
    plan_group.add_argument(
        "--merge-gap", type=float, default=90.0, help="合并相邻保留段的间隔，默认 90"
    )
    plan_group.add_argument(
        "--min-len", type=float, default=60.0, help="最短保留段时长，默认 60"
    )
    plan_group.add_argument(
        "--pad-before", type=float, default=6.0, help="每段前余量，默认 6"
    )
    plan_group.add_argument(
        "--pad-after", type=float, default=8.0, help="每段后余量，默认 8"
    )
    plan_group.add_argument(
        "--max-internal-gap",
        type=float,
        default=120.0,
        help="教学段内部允许的最大静音间隔，默认 120",
    )
    plan_group.add_argument(
        "--no-activity", action="store_true", help="关闭沉默演示保护（不计算画面活跃度）"
    )
    plan_group.add_argument(
        "--sparse-cpm", type=float, default=60.0, help="稀疏判定：每分钟字数阈值，默认 60"
    )
    plan_group.add_argument(
        "--activity-min-span",
        type=float,
        default=90.0,
        help="演示候选最短时长，默认 90",
    )
    plan_group.add_argument(
        "--activity-min",
        type=float,
        default=0.35,
        help="演示保留的画面活跃度阈值，默认 0.35",
    )
    plan_group.add_argument(
        "--activity-crop",
        default=None,
        help='只统计屏幕区域的 ffmpeg crop 表达式，例如 "iw-320:ih-180:0:0"',
    )

    cut = subparsers.add_parser(
        "cut",
        help="根据 plan.json 剪辑并拼接浓缩版",
        description="切片、拼接、写入章节与对照表。",
    )
    cut.add_argument("folder", help="场次文件夹")
    cut.add_argument(
        "--encoder",
        default="nvenc",
        choices=list(ENCODERS),
        help="编码方式：nvenc（默认）/ x264 / copy",
    )
    cut.add_argument("--cq", type=int, default=23, help="NVENC cq 或 x264 crf，默认 23")
    cut.add_argument(
        "--out-dir",
        default=None,
        help="浓缩版输出目录；默认写入该场次的工作目录",
    )
    cut.add_argument(
        "--work-dir",
        default=None,
        help="工作缓存根目录；实际使用 <根目录>/<场次名>，默认 <场次>/_work",
    )
    cut.add_argument(
        "--clean-clips",
        action="store_true",
        help="成片生成并校验时长成功后删除该场次的 clips 目录，默认关闭",
    )
    return parser


def parse_stages(text: str) -> list[str]:
    raw = [item.strip().lower() for item in str(text).split(",") if item.strip()]
    if not raw:
        raise CutterError(
            "--stages 不能为空。可用值：probe,transcribe,judge,plan\n"
            "例如：--stages probe,transcribe"
        )
    unknown = [item for item in raw if item not in STAGES]
    if unknown:
        raise CutterError(
            f"--stages 中有未知阶段：{', '.join(unknown)}\n"
            f"可用值：{', '.join(STAGES)}"
        )
    selected = set(raw)
    return [stage for stage in STAGES if stage in selected]


def _validate_numeric(args: argparse.Namespace) -> None:
    if args.command == "analyze":
        if args.window <= 0:
            raise CutterError("--window 必须大于 0。")
        if args.workers <= 0:
            raise CutterError("--workers 必须大于 0。")
        if args.beam <= 0:
            raise CutterError("--beam 必须大于 0。")
        for name in (
            "merge_gap",
            "min_len",
            "pad_before",
            "pad_after",
            "max_internal_gap",
            "sparse_cpm",
            "activity_min_span",
        ):
            value = getattr(args, name)
            if value < 0:
                raise CutterError(f"--{name.replace('_', '-')} 不能为负数。")
        if not 0.0 <= args.activity_min <= 1.0:
            raise CutterError("--activity-min 必须在 0 到 1 之间。")
    elif args.command == "cut":
        if not 1 <= args.cq <= 51:
            raise CutterError("--cq 必须在 1 到 51 之间。")
        if args.encoder not in ENCODERS:
            raise CutterError(
                f"未知编码方式：{args.encoder}\n可选值：{', '.join(ENCODERS)}"
            )


def find_scene_folders(root: Path) -> list[Path]:
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise CutterError(f"批处理根目录不存在：{root}")
    folders: list[Path] = []
    for child in root.iterdir():
        if not child.is_dir() or child.name.startswith("_"):
            continue
        has_video = any(
            item.is_file() and item.suffix.lower() in VIDEO_EXTENSIONS
            for item in child.iterdir()
        )
        if has_video:
            folders.append(child)
    folders.sort(key=lambda item: natural_sort_key(item.name))
    if not folders:
        raise CutterError(
            f"批处理根目录下没有找到包含视频的场次文件夹：{root}\n"
            "请确认每个场次是一个独立子文件夹，且里面有 mp4/mkv 等视频文件。"
        )
    return folders


def resolve_work_dir(scene: Path, work_root: str | Path | None) -> Path:
    """默认使用场次内 _work；指定根目录时按场次名隔离。"""
    scene = Path(scene)
    if work_root is None:
        return scene / "_work"
    return Path(work_root).expanduser().resolve() / scene.name


def analyze_scene(
    scene: Path,
    args: argparse.Namespace,
    stages: list[str],
) -> None:
    work_dir = resolve_work_dir(scene, args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    info("[阶段] 时间线（probe）")
    timeline = load_or_build_timeline(scene, work_dir)
    if stages == ["probe"]:
        info("[阶段] 仅执行 probe，已结束。")
        return

    sentences: list[dict[str, Any]] | None = None
    if "transcribe" in stages:
        info("[阶段] 转写（transcribe）")
        transcribe_options = TranscribeOptions(
            model=args.whisper_model,
            device=args.device,
            compute_type=args.compute_type,
            language=None if args.language.lower() == "auto" else args.language,
            prompt=args.prompt,
            beam_size=args.beam,
        )
        sentences = run_transcription(timeline, work_dir, transcribe_options)
    else:
        info("[转写] 未包含 transcribe 阶段，读取已有 transcript.json")
        sentences = load_transcript(work_dir)

    judge_options: JudgeOptions | None = None
    if "judge" in stages or "plan" in stages:
        model = resolve_llm_model(
            args.llm_model, use_openai=bool(args.llm_base_url)
        )
        judge_options = JudgeOptions(
            model=model,
            subject=args.subject or "",
            window=args.window,
            workers=args.workers,
            base_url=args.llm_base_url,
        )

    if "judge" in stages:
        info(f"[阶段] 大模型判断（judge，模型 {judge_options.model if judge_options else ''}）")
        assert judge_options is not None
        result = judge_transcript(sentences, work_dir, judge_options)
        info(
            f"[判断] 完成：共 {result.total_windows} 个窗口，"
            f"缓存命中 {result.cached} 个，失败 {result.failed} 个，"
            f"已标注 {len(result.labels)} 句。"
        )

    if "plan" in stages:
        info("[阶段] 生成剪辑清单（plan）")
        assert judge_options is not None
        labels = load_judge_labels(sentences, work_dir, judge_options)
        if not labels:
            if judge_cache_exists(work_dir, judge_options):
                warn(
                    "[清单] 判断缓存存在，但没有有效窗口结果；"
                    "本次所有句子将按 teach 保守保留。"
                )
            else:
                warn(
                    "[清单] 未找到大模型判断缓存，本次所有句子将按 teach 保守保留。\n"
                    "如需按内容筛选，请先运行 judge 阶段（需要设置 API Key）。"
                )

        plan_options = PlanOptions(
            merge_gap=args.merge_gap,
            min_len=args.min_len,
            pad_before=args.pad_before,
            pad_after=args.pad_after,
            max_internal_gap=args.max_internal_gap,
            activity=not args.no_activity,
            sparse_cpm=args.sparse_cpm,
            activity_min_span=args.activity_min_span,
            activity_min=args.activity_min,
            activity_crop=args.activity_crop,
        )

        activity_fn = None
        if plan_options.activity:
            activity_cache = ActivityCache(work_dir / "activity.json")

            def compute_activity(start: float, end: float) -> float | None:
                return compute_span_activity(
                    timeline,
                    start,
                    end,
                    plan_options.activity_crop,
                    activity_cache,
                )

            activity_fn = compute_activity

        result = build_plan(
            sentences,
            labels,
            timeline.total,
            plan_options,
            activity_fn=activity_fn,
        )
        write_plan_outputs(work_dir, result.plan, result.removed, timeline)
        ranges = result.plan["ranges"]
        info(
            f"[清单] 教学段 {result.stats.teach_segments} 个，"
            f"演示候选 {result.stats.demo_candidates} 个，"
            f"演示保留 {result.stats.demo_segments} 个，"
            f"过短丢弃 {result.stats.dropped_short} 段。"
        )
        info(
            f"[清单] 最终保留 {len(ranges)} 段，共 "
            f"{result.plan['kept']:.1f} 秒；"
            f"剔除报告含 {len(result.removed)} 个 ≥30 秒片段。"
        )
        info(
            f"[清单] 已写入：{work_dir / 'plan.json'}、"
            f"{work_dir / 'plan.txt'}、{work_dir / 'removed.txt'}"
        )

    info("[完成] analyze 结束。下一步可运行 cut 生成浓缩版。")


def cut_scene(scene: Path, args: argparse.Namespace) -> None:
    work_dir = resolve_work_dir(scene, args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    timeline = load_or_build_timeline(scene, work_dir)
    plan = read_json(work_dir / "plan.json", None)
    if not isinstance(plan, dict):
        raise CutterError(
            "缺少剪辑清单 plan.json。\n"
            "请先运行：\n"
            f'    python -m lecture_cutter analyze "{scene}" --subject "这个系列教什么"'
        )

    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else None
    options = CutOptions(
        encoder=args.encoder,
        cq=args.cq,
        out_dir=out_dir,
        work_dir=work_dir,
        clean_clips=args.clean_clips,
    )
    run_cut(scene, timeline, plan, options)


def _run_batch_analyze(
    args: argparse.Namespace, stages: list[str]
) -> int:
    root = Path(args.folder).expanduser().resolve()
    scenes = find_scene_folders(root)
    info(f"[批处理] 共发现 {len(scenes)} 个场次：")
    for index, scene in enumerate(scenes, start=1):
        info(f"  {index}. {scene.name}")

    failures: list[tuple[Path, str]] = []
    for index, scene in enumerate(scenes, start=1):
        info("")
        info("=" * 72)
        info(f"[批处理] 场次 {index}/{len(scenes)}：{scene.name}")
        info("=" * 72)
        try:
            analyze_scene(scene, args, stages)
        except CutterError as exc:
            error(f"场次失败：{scene.name}\n{exc}")
            failures.append((scene, str(exc)))
        except Exception as exc:  # 保证单个场次失败不终止整批
            error(
                f"场次失败（未预期错误）：{scene.name}\n"
                f"{type(exc).__name__}: {exc}"
            )
            failures.append((scene, f"{type(exc).__name__}: {exc}"))

    info("")
    info("=" * 72)
    if failures:
        error(f"批处理结束：成功 {len(scenes) - len(failures)} 个，失败 {len(failures)} 个。")
        for scene, message in failures:
            error(f"  - {scene.name}：{message.splitlines()[0]}")
        return 1
    info(f"批处理全部完成：{len(scenes)} 个场次成功。")
    return 0


def _run_analyze(args: argparse.Namespace) -> int:
    stages = parse_stages(args.stages)
    if ("judge" in stages or "plan" in stages) and not (
        args.subject and args.subject.strip()
    ):
        raise CutterError(
            "缺少 --subject。\n"
            "只要包含 judge 或 plan 阶段，就必须说明这个系列直播教的内容，\n"
            '例如：--subject "Python 数据分析入门"'
        )
    _validate_numeric(args)
    ensure_media_tools()

    scene = Path(args.folder).expanduser().resolve()
    args.folder = str(scene)
    if args.batch:
        return _run_batch_analyze(args, stages)

    if not scene.is_dir():
        raise CutterError(f"场次文件夹不存在：{scene}")
    analyze_scene(scene, args, stages)
    return 0


def _run_cut(args: argparse.Namespace) -> int:
    _validate_numeric(args)
    ensure_media_tools()
    scene = Path(args.folder).expanduser().resolve()
    if not scene.is_dir():
        raise CutterError(f"场次文件夹不存在：{scene}")
    cut_scene(scene, args)
    return 0


def main(argv: list[str] | None = None) -> int:
    setup_console()
    load_env_file(Path.cwd() / ".env")
    load_env_file(Path(__file__).resolve().parents[2] / ".env")
    try:
        parser = build_parser()
        args = parser.parse_args(argv)
    except CutterError as exc:
        error(str(exc))
        return 2

    try:
        if args.command == "analyze":
            return _run_analyze(args)
        if args.command == "cut":
            return _run_cut(args)
        raise CutterError(f"未知命令：{args.command}")
    except KeyboardInterrupt:
        info(
            "\n已中断。所有已完成的结果都已写入 _work，"
            "重新运行同一命令会从断点继续。"
        )
        return 130
    except CutterError as exc:
        error(str(exc))
        return 2
    except Exception as exc:
        error(f"未预期的错误：{type(exc).__name__}: {exc}")
        info(
            "建议：先用 --stages 分步运行定位问题；"
            "如果仍然无法解决，请把上面的错误信息反馈。"
        )
        return 1
