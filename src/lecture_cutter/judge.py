"""大模型窗口判断：提示词、容错解析、并发请求与断点缓存。"""

from __future__ import annotations

import json
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from .utils import (
    CutterError,
    atomic_write_json,
    format_hms,
    info,
    read_json,
    sha1_text,
    warn,
)

DEFAULT_ANTHROPIC_MODEL = "claude-haiku-5-5"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
VALID_LABELS = {"teach", "chat", "tech"}

SYSTEM_PROMPT = "你是严谨的直播录像内容分析助手，只输出 JSON，不要输出任何解释。"


@dataclass
class Window:
    lo: int
    hi: int
    sentences: list[dict[str, Any]]
    before: list[dict[str, Any]]
    after: list[dict[str, Any]]


@dataclass
class JudgeOptions:
    model: str
    subject: str
    window: int = 240
    workers: int = 4
    base_url: str | None = None


@dataclass
class JudgeResult:
    labels: dict[int, dict[str, str]] = field(default_factory=dict)
    total_windows: int = 0
    failed: int = 0
    cached: int = 0


class LLMBackend(Protocol):
    def complete(self, system: str, user: str) -> str:
        ...


def resolve_llm_model(cli_model: str | None, *, use_openai: bool) -> str:
    if cli_model:
        return cli_model
    env_model = os.environ.get("CUTTER_MODEL")
    if env_model:
        return env_model
    return DEFAULT_OPENAI_MODEL if use_openai else DEFAULT_ANTHROPIC_MODEL


def build_windows(
    sentences: list[dict[str, Any]],
    window_seconds: int = 240,
    max_sentences: int = 150,
) -> list[Window]:
    """按约 window_seconds 秒、每窗最多 max_sentences 句切分，并附加 6 句上文 / 3 句下文。"""
    if not sentences:
        return []
    windows: list[Window] = []
    total = len(sentences)
    index = 0
    while index < total:
        start_time = float(sentences[index]["s"])
        end = index
        while end < total:
            if end > index and end - index >= max_sentences:
                break
            if (
                end > index
                and float(sentences[end]["s"]) - start_time > window_seconds
            ):
                break
            end += 1
        chunk = sentences[index:end]
        windows.append(
            Window(
                lo=int(chunk[0]["i"]),
                hi=int(chunk[-1]["i"]),
                sentences=chunk,
                before=sentences[max(0, index - 6) : index],
                after=sentences[end : end + 3],
            )
        )
        index = end
    return windows


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return int(value)
        return None
    if isinstance(value, str):
        text = value.strip()
        if re.fullmatch(r"[+-]?\d+", text):
            return int(text)
    return None


def parse_ranges(text: str, lo: int, hi: int) -> list[dict[str, Any]]:
    """容错解析模型输出：提取第一个 { 到最后一个 }，裁剪越界序号，非法标签按 teach。"""
    if not isinstance(text, str):
        return []
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return []
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return []
    if not isinstance(data, dict):
        return []
    raw_ranges = data.get("ranges")
    if not isinstance(raw_ranges, list):
        return []

    ranges: list[dict[str, Any]] = []
    for item in raw_ranges:
        if not isinstance(item, dict):
            continue
        first = _as_int(item.get("from"))
        last = _as_int(item.get("to"))
        if first is None or last is None:
            continue
        first = max(lo, min(hi, first))
        last = max(lo, min(hi, last))
        if first > last:
            continue
        label = str(item.get("label", "")).strip().lower()
        if label not in VALID_LABELS:
            label = "teach"
        topic = str(item.get("topic", "")).strip().replace("\r", " ").replace("\n", " ")
        topic = topic[:20]
        ranges.append({"from": first, "to": last, "label": label, "topic": topic})
    ranges.sort(key=lambda entry: (entry["from"], entry["to"]))
    return ranges


def ranges_to_labels(
    ranges: list[dict[str, Any]], lo: int, hi: int
) -> dict[int, dict[str, str]]:
    labels: dict[int, dict[str, str]] = {}
    for entry in ranges:
        first = max(lo, int(entry["from"]))
        last = min(hi, int(entry["to"]))
        for index in range(first, last + 1):
            labels[index] = {
                "label": str(entry.get("label", "teach")),
                "topic": str(entry.get("topic", "")),
            }
    return labels


def _sentence_line(sentence: dict[str, Any]) -> str:
    return (
        f"[{int(sentence['i'])}] {format_hms(float(sentence['s']))} "
        f"{str(sentence['t']).strip()}"
    )


def build_prompt(subject: str, window: Window) -> str:
    before_lines = [_sentence_line(item) for item in window.before] or ["（无）"]
    target_lines = [_sentence_line(item) for item in window.sentences]
    after_lines = [_sentence_line(item) for item in window.after] or ["（无）"]

    lines = [
        "你是直播录像的内容筛选助手。我会给你一段直播的语音转写（可能有错别字），"
        "每行格式为：[序号] 时间 文字。",
        f"这个系列直播教的内容是：{subject}",
        "",
        "类别含义：",
        "teach：与教学主题相关的讲解、示范、答疑、总结",
        "chat：闲聊、生活琐事、无关话题、寒暄、感谢打赏、广告",
        "tech：设备/网络/直播间调试和等待",
        "",
        "【上文】（只读语境，不要标注）",
        *before_lines,
        "",
        "【待标注】",
        *target_lines,
        "",
        "【下文】（只读语境，不要标注）",
        *after_lines,
        "",
        "请把【待标注】部分按顺序切成若干连续区间，给每个区间一个类别：teach / chat / tech。",
        "规则：",
        "1) 区间必须按顺序覆盖【待标注】的全部序号，不重叠、不遗漏；边界落在句子边界上。",
        "2) 只要是在讲与教学内容相关的知识、方法或操作，哪怕口语化、啰嗦、有口误，也标 teach。",
        "3) 拿不准时标 teach（宁可多留，不要漏掉）。",
        "4) 【上文】【下文】只用于理解语境，不要标注。",
        "5) topic 不超过 20 个字。",
        "只输出 JSON，不要任何其他文字。",
        '格式：{"ranges":[{"from":序号,"to":序号,"label":"teach","topic":"不超过20字的概括"}]}',
    ]
    return "\n".join(lines)


def judge_cache_path(
    work_dir: Path, model: str, subject: str, window: int
) -> Path:
    digest = sha1_text(f"{model}|{subject}|{window}")[:12]
    return Path(work_dir) / f"judge_{digest}.json"


def window_cache_key(window: Window) -> str:
    """窗口位置 + 当前正文指纹；重新转写后不能复用同序号的旧判断。"""
    text = "".join(str(item.get("t", "")) for item in window.sentences)
    fingerprint = sha1_text(text)[:8]
    return f"{window.lo}-{window.hi}-{fingerprint}"


class JudgeCache:
    """judge_<哈希>.json 的读写；只保存成功解析的窗口。"""

    def __init__(self, path: Path, model: str, subject: str, window: int):
        self.path = Path(path)
        self.model = model
        self.subject = subject
        self.window = window
        raw = read_json(self.path, None)
        windows = raw.get("windows") if isinstance(raw, dict) else None
        self.windows: dict[str, Any] = windows if isinstance(windows, dict) else {}

    def get(self, window: Window) -> list[dict[str, Any]] | None:
        entry = self.windows.get(window_cache_key(window))
        if not isinstance(entry, dict):
            return None
        ranges = entry.get("ranges")
        if not isinstance(ranges, list):
            return None
        return ranges

    def put(self, window: Window, ranges: list[dict[str, Any]]) -> None:
        self.windows[window_cache_key(window)] = {"ranges": ranges}
        atomic_write_json(
            self.path,
            {
                "version": 1,
                "model": self.model,
                "subject": self.subject,
                "window": self.window,
                "windows": self.windows,
            },
        )


class AnthropicBackend:
    def __init__(self, model: str):
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise CutterError(
                "未检测到环境变量 ANTHROPIC_API_KEY。\n"
                "请在 PowerShell 中设置（当前窗口有效）：\n"
                '    $env:ANTHROPIC_API_KEY="sk-ant-..."\n'
                "永久设置（设置后重新打开终端）：\n"
                '    [Environment]::SetEnvironmentVariable("ANTHROPIC_API_KEY","sk-ant-...","User")'
            )
        try:
            import anthropic
        except ImportError as exc:
            raise CutterError(
                "未安装 anthropic 包。\n请执行：\n    pip install anthropic"
            ) from exc
        self.model = model
        self._client = anthropic.Anthropic(
            api_key=api_key,
            max_retries=5,
            timeout=180.0,
        )

    def complete(self, system: str, user: str) -> str:
        response = self._client.messages.create(
            model=self.model,
            max_tokens=4096,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        parts: list[str] = []
        for block in getattr(response, "content", []) or []:
            if getattr(block, "type", "") == "text":
                parts.append(str(getattr(block, "text", "")))
        return "\n".join(parts).strip()


class OpenAICompatBackend:
    def __init__(self, model: str, base_url: str):
        api_key = os.environ.get("CUTTER_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise CutterError(
                "未检测到 OpenAI 兼容接口的 API Key。\n"
                "请设置环境变量 CUTTER_API_KEY（或 OPENAI_API_KEY）。\n"
                "PowerShell 当前窗口：\n"
                '    $env:CUTTER_API_KEY="sk-..."\n'
                "永久设置（设置后重新打开终端）：\n"
                '    [Environment]::SetEnvironmentVariable("CUTTER_API_KEY","sk-...","User")\n'
                f"接口地址：{base_url}"
            )
        try:
            import openai
        except ImportError as exc:
            raise CutterError(
                "你使用了 --llm-base-url，需要安装 openai 包：\n"
                "    pip install openai"
            ) from exc
        self.model = model
        self.base_url = base_url
        self._client = openai.OpenAI(
            api_key=api_key,
            base_url=base_url,
            max_retries=5,
            timeout=180.0,
        )

    def complete(self, system: str, user: str) -> str:
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.0,
            max_tokens=4096,
        )
        content = response.choices[0].message.content or ""
        return str(content).strip()


def create_llm_backend(model: str, base_url: str | None = None) -> LLMBackend:
    if base_url:
        return OpenAICompatBackend(model, base_url)
    return AnthropicBackend(model)


def _request_window(backend: LLMBackend, subject: str, window: Window) -> str:
    return backend.complete(SYSTEM_PROMPT, build_prompt(subject, window))


def judge_transcript(
    sentences: list[dict[str, Any]],
    work_dir: Path,
    options: JudgeOptions,
    *,
    backend: LLMBackend | None = None,
    backend_factory: Callable[[], LLMBackend] | None = None,
) -> JudgeResult:
    windows = build_windows(sentences, options.window)
    if not windows:
        warn("[判断] 转写为空，跳过内容判断。")
        return JudgeResult()

    cache = JudgeCache(
        judge_cache_path(work_dir, options.model, options.subject, options.window),
        options.model,
        options.subject,
        options.window,
    )
    pending = [
        window for window in windows if cache.get(window) is None
    ]
    cached_count = len(windows) - len(pending)
    if cached_count:
        info(f"[判断] 命中缓存 {cached_count}/{len(windows)} 个窗口。")

    if pending:
        active_backend = backend
        if active_backend is None:
            active_backend = (
                backend_factory()
                if backend_factory is not None
                else create_llm_backend(options.model, options.base_url)
            )
        workers = max(1, min(options.workers, len(pending)))
        info(
            f"[判断] 需要请求 {len(pending)} 个窗口"
            f"（模型 {options.model}，并发 {workers}）。"
        )
        completed = 0
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    _request_window, active_backend, options.subject, window
                ): window
                for window in pending
            }
            for future in as_completed(futures):
                window = futures[future]
                completed += 1
                try:
                    raw_text = future.result()
                    ranges = parse_ranges(raw_text, window.lo, window.hi)
                    if not ranges:
                        raise ValueError("模型返回内容无法解析为有效区间")
                except Exception as exc:
                    warn(
                        f"[判断] 窗口 {window.lo}-{window.hi} 失败："
                        f"{str(exc)[:300]}"
                    )
                else:
                    cache.put(window, ranges)
                info(f"[判断] 进度 {completed}/{len(pending)}")

    labels: dict[int, dict[str, str]] = {}
    for window in windows:
        ranges = cache.get(window)
        if ranges:
            labels.update(ranges_to_labels(ranges, window.lo, window.hi))

    failed = sum(
        1 for window in windows if cache.get(window) is None
    )
    if failed:
        warn(
            f"[判断] 共 {len(windows)} 个窗口，其中 {failed} 个失败。\n"
            "失败的窗口不会写入缓存，本次 plan 会把它们覆盖的句子按教学保留；"
            "下次运行 analyze 会自动重试这些窗口。"
        )
    else:
        info(f"[判断] 全部 {len(windows)} 个窗口判断完成。")

    return JudgeResult(
        labels=labels,
        total_windows=len(windows),
        failed=failed,
        cached=cached_count,
    )


def load_judge_labels(
    sentences: list[dict[str, Any]],
    work_dir: Path,
    options: JudgeOptions,
) -> dict[int, dict[str, str]]:
    """按当前转写重新开窗，只读取与窗口位置及文本指纹都匹配的缓存。"""
    path = judge_cache_path(work_dir, options.model, options.subject, options.window)
    data = read_json(path, None)
    if not isinstance(data, dict):
        return {}
    raw_windows = data.get("windows")
    if not isinstance(raw_windows, dict):
        return {}

    labels: dict[int, dict[str, str]] = {}
    for window in build_windows(sentences, options.window):
        entry = raw_windows.get(window_cache_key(window))
        if not isinstance(entry, dict):
            continue
        ranges = entry.get("ranges")
        if not isinstance(ranges, list):
            continue
        try:
            labels.update(ranges_to_labels(ranges, window.lo, window.hi))
        except (TypeError, ValueError, KeyError):
            continue
    return labels


def judge_cache_exists(work_dir: Path, options: JudgeOptions) -> bool:
    return judge_cache_path(
        work_dir, options.model, options.subject, options.window
    ).exists()
