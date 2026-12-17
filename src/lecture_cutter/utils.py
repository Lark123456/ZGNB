"""通用工具：控制台编码、日志、原子写盘、ffmpeg/ffprobe 封装、时间格式化。"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any, Sequence


class CutterError(Exception):
    """可以直接展示给用户的中文错误（不打印 traceback）。"""


_FFMPEG_MISSING = (
    "未找到 ffmpeg。\n"
    "请在 PowerShell 中执行以下命令安装：\n"
    "    winget install Gyan.FFmpeg\n"
    "安装完成后关闭并重新打开 PowerShell，运行 ffmpeg -version 确认可用。"
)

_FFPROBE_MISSING = (
    "未找到 ffprobe（通常与 ffmpeg 一起安装）。\n"
    "请在 PowerShell 中执行以下命令安装：\n"
    "    winget install Gyan.FFmpeg\n"
    "安装完成后关闭并重新打开 PowerShell，运行 ffprobe -version 确认可用。"
)


def setup_console() -> None:
    """Windows 控制台统一使用 UTF-8，避免中文/路径乱码。"""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass


def load_env_file(path: Path) -> None:
    """可选加载 .env（KEY=VALUE），不覆盖已存在的环境变量，也不记录值。"""
    path = Path(path)
    if not path.is_file():
        return
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key, value)


def info(message: str = "") -> None:
    print(message, flush=True)


def warn(message: str) -> None:
    print(f"[警告] {message}", flush=True)


def error(message: str) -> None:
    print(f"[错误] {message}", file=sys.stderr, flush=True)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def format_hms(seconds: float) -> str:
    """把秒数格式化为 H:MM:SS（小时不补零）。"""
    total = max(0, int(round(float(seconds))))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}"


def format_duration_cn(seconds: float) -> str:
    total = max(0, int(round(float(seconds))))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    parts: list[str] = []
    if hours:
        parts.append(f"{hours}小时")
    if minutes:
        parts.append(f"{minutes}分")
    if secs or not parts:
        parts.append(f"{secs}秒")
    return "".join(parts)


def format_seconds(seconds: float) -> str:
    return f"{float(seconds):.1f} 秒"


_CN_DIGITS = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000}
_CN_BIG_UNITS = {"万": 10000, "亿": 100000000}
_CN_TOKEN_RE = re.compile(r"(\d+|[零〇一二两三四五六七八九十百千万亿]+)")


def _chinese_number_to_int(text: str) -> int | None:
    """把「一」「十二」「一百零一」「五三一」等中文数字转成整数。"""
    if not text:
        return None
    if not any(char in "十百千万亿" for char in text):
        value = 0
        for char in text:
            digit = _CN_DIGITS.get(char)
            if digit is None:
                return None
            value = value * 10 + digit
        return value

    total = 0
    section = 0
    number = 0
    for char in text:
        if char in _CN_DIGITS:
            number = _CN_DIGITS[char]
        elif char in _CN_UNITS:
            if number == 0:
                number = 1
            section += number * _CN_UNITS[char]
            number = 0
        elif char in _CN_BIG_UNITS:
            section += number
            if char == "万":
                total += section * 10000
            else:
                total = (total + section) * 100000000
            section = 0
            number = 0
        else:
            return None
    return total + section + number


def natural_sort_key(name: str) -> tuple[tuple[int, Any], ...]:
    """自然排序：part2 排在 part10 前面，中文序号「第一/第二」也能正确排序。"""
    key: list[tuple[int, Any]] = []
    for part in _CN_TOKEN_RE.split(name):
        if not part:
            continue
        if part.isdigit():
            key.append((0, int(part)))
            continue
        if all(char in _CN_DIGITS or char in _CN_UNITS or char in _CN_BIG_UNITS for char in part):
            value = _chinese_number_to_int(part)
            if value is not None:
                key.append((0, value))
                continue
        key.append((1, part.casefold()))
    return tuple(key)


def unique_preserve(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def sha1_text(text: str) -> str:
    import hashlib

    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def atomic_write_json(path: Path, data: Any) -> None:
    atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def read_json(path: Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        warn(f"读取文件失败，将忽略：{path}（{exc}）")
        return default


def quote_command(command: Sequence[Any]) -> str:
    return subprocess.list2cmdline([str(part) for part in command])


def _creation_flags() -> int:
    if os.name == "nt":
        return getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return 0


def require_ffmpeg() -> str:
    executable = shutil.which("ffmpeg")
    if not executable:
        raise CutterError(_FFMPEG_MISSING)
    return executable


def require_ffprobe() -> str:
    executable = shutil.which("ffprobe")
    if not executable:
        raise CutterError(_FFPROBE_MISSING)
    return executable


def ensure_media_tools() -> None:
    require_ffmpeg()
    require_ffprobe()


def _run_tool(
    executable: str,
    args: Sequence[str],
    *,
    cwd: Path | None = None,
    capture_stdout: bool = False,
    timeout: float | None = None,
) -> bytes:
    command = [executable, *args]
    try:
        process = subprocess.run(
            command,
            cwd=str(cwd) if cwd is not None else None,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE if capture_stdout else subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=timeout,
            creationflags=_creation_flags(),
        )
    except FileNotFoundError as exc:
        raise CutterError(
            f"无法启动程序：{executable}\n请确认它已安装并在 PATH 中。"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise CutterError(
            f"命令执行超时：\n{quote_command(command)}\n"
            f"超时时间：{timeout} 秒"
        ) from exc

    stderr = (process.stderr or b"").decode("utf-8", errors="replace")
    if process.returncode != 0:
        tail = stderr[-1500:]
        raise CutterError(
            "命令执行失败（退出码 "
            f"{process.returncode}）：\n{quote_command(command)}\n"
            "--- 错误输出末尾 1500 字符 ---\n"
            f"{tail}"
        )
    return process.stdout or b""


def run_ffmpeg(
    args: Sequence[str],
    *,
    cwd: Path | None = None,
    capture_stdout: bool = False,
    timeout: float | None = None,
) -> bytes:
    """统一封装 ffmpeg 调用；失败时抛出带完整命令和 stderr 末尾的中文错误。"""
    executable = require_ffmpeg()
    return _run_tool(
        executable,
        ["-nostdin", *args],
        cwd=cwd,
        capture_stdout=capture_stdout,
        timeout=timeout,
    )


def run_ffprobe(args: Sequence[str], *, timeout: float = 120.0) -> str:
    executable = require_ffprobe()
    output = _run_tool(
        executable,
        list(args),
        capture_stdout=True,
        timeout=timeout,
    )
    return output.decode("utf-8", errors="replace")


def probe_duration(path: Path) -> float:
    """读取媒体文件时长（秒），失败时给出中文错误。"""
    path = Path(path)
    output = run_ffprobe(
        [
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=duration",
            "-of",
            "json",
            str(path),
        ]
    )
    try:
        data = json.loads(output)
    except json.JSONDecodeError as exc:
        raise CutterError(f"无法解析 ffprobe 输出：{path}\n{output[-1500:]}") from exc

    format_info = data.get("format") or {}
    format_duration = format_info.get("duration")
    if format_duration is not None:
        try:
            number = float(format_duration)
        except (TypeError, ValueError):
            number = 0.0
        if math.isfinite(number) and number > 0:
            return number

    candidates: list[float] = []
    for stream in data.get("streams") or []:
        if not isinstance(stream, dict):
            continue
        if stream.get("codec_type") not in ("video", "audio"):
            continue
        value = stream.get("duration")
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number) and number > 0:
            candidates.append(number)

    if not candidates:
        raise CutterError(
            f"无法读取视频时长：{path}\n"
            "请确认文件没有损坏，并且是 ffmpeg 支持的视频格式。"
        )
    return max(candidates)


def ff_escape(value: str) -> str:
    """转义 FFMETADATA1 中的特殊字符（\\ = ; # 与换行）。"""
    text = value.replace("\\", "\\\\")
    for char in ("=", ";", "#"):
        text = text.replace(char, "\\" + char)
    text = text.replace("\r", " ").replace("\n", " ")
    return text
