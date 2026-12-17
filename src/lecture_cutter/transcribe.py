"""语音转写：后端接口、faster-whisper 实现、过滤与整场时间线合并。"""

from __future__ import annotations

import os
import re
import site
import sysconfig
import tempfile
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .timeline import Timeline
from .utils import (
    CutterError,
    atomic_write_json,
    atomic_write_text,
    clamp,
    format_hms,
    info,
    read_json,
    warn,
)

DEFAULT_WHISPER_MODEL = "large-v3-turbo"
DEFAULT_PROMPT_ZH = "以下是普通话的句子。"
JUNK_MARKERS = (
    "请不吝点赞",
    "订阅",
    "字幕志愿者",
    "amara.org",
    "thanks for watching",
    "谢谢观看",
    "感谢观看",
)

_CUDA_HINT = (
    "如果使用 GPU 转写，请确认 CUDA 12 运行库与 cuDNN 9 已安装：\n"
    '    pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"\n'
    "或者安装 CUDA Toolkit 12.x + cuDNN 9，并重新打开终端。\n"
    "也可以先加 --device cpu 试通流程（速度较慢）。"
)

_DLL_HANDLES: list[Any] = []


@dataclass
class TranscriptSegment:
    s: float
    e: float
    t: str
    no_speech_prob: float = 0.0
    avg_logprob: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "s": round(float(self.s), 3),
            "e": round(float(self.e), 3),
            "t": self.t,
            "no_speech_prob": round(float(self.no_speech_prob), 4),
            "avg_logprob": round(float(self.avg_logprob), 4),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TranscriptSegment":
        return cls(
            s=float(data.get("s", 0.0)),
            e=float(data.get("e", 0.0)),
            t=str(data.get("t", "")),
            no_speech_prob=float(data.get("no_speech_prob", 0.0) or 0.0),
            avg_logprob=float(data.get("avg_logprob", 0.0) or 0.0),
        )


@dataclass
class TranscribeOptions:
    model: str = DEFAULT_WHISPER_MODEL
    device: str = "cuda"
    compute_type: str = "int8_float16"
    language: str | None = "zh"
    prompt: str | None = None
    beam_size: int = 1

    def effective_prompt(self) -> str | None:
        if self.prompt:
            return self.prompt
        if self.language == "zh":
            return DEFAULT_PROMPT_ZH
        return None

    def cache_params(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "language": self.language,
            "prompt": self.effective_prompt(),
            "beam_size": self.beam_size,
        }


class TranscriptionBackend(Protocol):
    """转写后端接口；以后可以替换为 FunASR/Paraformer 等实现。"""

    def transcribe(self, media_path: Path, duration: float) -> list[TranscriptSegment]:
        ...


def _setup_cuda_dll_paths() -> list[Path]:
    """Windows 下把 site-packages/nvidia/*/bin 加入 DLL 搜索路径。"""
    if os.name != "nt":
        return []

    roots: list[Path] = []
    try:
        import nvidia  # type: ignore

        for entry in getattr(nvidia, "__path__", []):
            roots.append(Path(entry))
    except Exception:
        pass

    candidates: list[str] = []
    try:
        candidates.extend(site.getsitepackages())
        candidates.append(site.getusersitepackages())
    except Exception:
        pass
    try:
        paths = sysconfig.get_paths()
        for key in ("purelib", "platlib"):
            if paths.get(key):
                candidates.append(paths[key])
    except Exception:
        pass

    for base in candidates:
        try:
            nvidia_dir = Path(base) / "nvidia"
            if nvidia_dir.is_dir():
                roots.append(nvidia_dir)
        except OSError:
            continue

    bin_dirs: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        try:
            resolved_root = root.resolve()
        except OSError:
            resolved_root = root
        for bin_dir in resolved_root.glob("*/bin"):
            if not bin_dir.is_dir():
                continue
            key = str(bin_dir).casefold()
            if key in seen:
                continue
            seen.add(key)
            bin_dirs.append(bin_dir)

    if not bin_dirs:
        return []

    path_parts = [str(item) for item in bin_dirs]
    os.environ["PATH"] = os.pathsep.join(path_parts + [os.environ.get("PATH", "")])
    for bin_dir in bin_dirs:
        try:
            _DLL_HANDLES.append(os.add_dll_directory(str(bin_dir)))
        except (AttributeError, OSError):
            pass
    info(f"[转写] 已把 {len(bin_dirs)} 个 CUDA/cuDNN DLL 目录加入搜索路径。")
    return bin_dirs


def is_junk_text(text: str) -> bool:
    if len(text) >= 30:
        return False
    lowered = text.lower()
    return any(marker in lowered for marker in JUNK_MARKERS)


def filter_segments(segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
    """按规则过滤字幕幻觉、低置信度静音与连续重复句。"""
    kept: list[TranscriptSegment] = []
    previous_raw: str | None = None
    for segment in segments:
        text = (segment.t or "").strip()
        duplicated = previous_raw is not None and text == previous_raw
        previous_raw = text
        if not text or duplicated:
            continue
        if is_junk_text(text):
            continue
        if segment.no_speech_prob > 0.85 and segment.avg_logprob < -1.0:
            continue
        kept.append(
            TranscriptSegment(
                s=segment.s,
                e=segment.e,
                t=text,
                no_speech_prob=segment.no_speech_prob,
                avg_logprob=segment.avg_logprob,
            )
        )
    return kept


class FasterWhisperBackend:
    """默认转写后端；只有真正需要转写时才会导入 faster_whisper。"""

    def __init__(self, options: TranscribeOptions):
        self.options = options
        self._model: Any = None
        self._active_compute_type: str | None = None

    def _ensure_model(self) -> None:
        if self._model is not None:
            return

        _setup_cuda_dll_paths()
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise CutterError(
                "未安装 faster-whisper。\n"
                "请执行：\n"
                "    pip install faster-whisper\n"
                "安装后重新运行。"
            ) from exc

        if self.options.device == "cpu":
            candidates = ["int8"]
        else:
            candidates = []
            for compute_type in (
                self.options.compute_type,
                "int8_float16",
                "float16",
                "int8",
            ):
                if compute_type not in candidates:
                    candidates.append(compute_type)

        errors: list[str] = []
        for compute_type in candidates:
            info(
                f"[转写] 正在加载模型 {self.options.model}"
                f"（device={self.options.device}, compute_type={compute_type}）……"
                "首次使用会自动下载模型，请耐心等待。"
            )
            try:
                self._model = WhisperModel(
                    self.options.model,
                    device=self.options.device,
                    compute_type=compute_type,
                )
                self._active_compute_type = compute_type
                break
            except Exception as exc:
                errors.append(f"{compute_type}: {exc}")
                warn(f"以 compute_type={compute_type} 加载失败，尝试降级……")

        if self._model is None:
            detail = "\n".join(errors[-4:])
            raise CutterError(
                "转写模型加载失败。\n"
                f"模型：{self.options.model}\n"
                f"设备：{self.options.device}\n"
                f"尝试过的 compute_type：{', '.join(candidates)}\n"
                f"{_CUDA_HINT}\n"
                "--- 原始错误 ---\n"
                f"{detail[-1500:]}"
            )

        self._warmup()

    def _warmup(self) -> None:
        info("[转写] 正在用 1 秒静音预热模型……")
        fd, temp_name = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            with wave.open(temp_name, "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(16000)
                handle.writeframes(b"\x00\x00" * 16000)
            segments, _ = self._model.transcribe(
                temp_name,
                language=None,
                beam_size=1,
                vad_filter=False,
                condition_on_previous_text=False,
            )
            for _segment in segments:
                pass
        except Exception as exc:
            raise CutterError(
                "转写预热失败，通常是 CUDA / cuDNN 运行库缺失或版本不匹配。\n"
                f"{_CUDA_HINT}\n"
                "--- 原始错误 ---\n"
                f"{str(exc)[-1500:]}"
            ) from exc
        finally:
            try:
                os.unlink(temp_name)
            except OSError:
                pass
        info("[转写] 预热完成。")

    def transcribe(self, media_path: Path, duration: float) -> list[TranscriptSegment]:
        self._ensure_model()
        segments, _media_info = self._model.transcribe(
            str(media_path),
            language=self.options.language,
            initial_prompt=self.options.effective_prompt(),
            beam_size=self.options.beam_size,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
            condition_on_previous_text=False,
            word_timestamps=False,
        )

        result: list[TranscriptSegment] = []
        last_report = time.monotonic()
        for segment in segments:
            result.append(
                TranscriptSegment(
                    s=float(getattr(segment, "start", 0.0) or 0.0),
                    e=float(getattr(segment, "end", 0.0) or 0.0),
                    t=str(getattr(segment, "text", "") or "").strip(),
                    no_speech_prob=float(
                        getattr(segment, "no_speech_prob", 0.0) or 0.0
                    ),
                    avg_logprob=float(getattr(segment, "avg_logprob", 0.0) or 0.0),
                )
            )
            now = time.monotonic()
            if now - last_report >= 5:
                info(
                    f"[转写] {media_path.name} 进度 "
                    f"{format_hms(result[-1].e)} / {format_hms(duration)}"
                )
                last_report = now
        info(f"[转写] {media_path.name} 解码完成，原始 {len(result)} 句。")
        return result


def transcript_cache_path(work_dir: Path, video: Path) -> Path:
    stem = re.sub(r'[<>:"/\\|?*]', "_", video.stem)
    return Path(work_dir) / "transcripts" / f"{stem}_{video.stat().st_size}.json"


def _load_cached_segments(
    cache_path: Path, options: TranscribeOptions
) -> list[TranscriptSegment] | None:
    data = read_json(cache_path, None)
    if not isinstance(data, dict):
        return None
    if data.get("params") != options.cache_params():
        return None
    raw_segments = data.get("segments")
    if not isinstance(raw_segments, list):
        return None
    try:
        return [TranscriptSegment.from_dict(item) for item in raw_segments]
    except (TypeError, ValueError, AttributeError):
        return None


def _write_cache(
    cache_path: Path,
    video: Path,
    options: TranscribeOptions,
    segments: list[TranscriptSegment],
) -> None:
    atomic_write_json(
        cache_path,
        {
            "version": 1,
            "name": video.name,
            "path": str(video.resolve()),
            "size": video.stat().st_size,
            "params": options.cache_params(),
            "segments": [segment.to_dict() for segment in segments],
        },
    )


def _merge_to_timeline(
    timeline: Timeline,
    per_file: dict[int, list[TranscriptSegment]],
) -> list[dict[str, Any]]:
    sentences: list[dict[str, Any]] = []
    for index, item in enumerate(timeline.files):
        segments = per_file.get(index, [])
        for segment in segments:
            start = clamp(float(segment.s), 0.0, item.duration)
            end = clamp(float(segment.e), 0.0, item.duration)
            if end - start <= 0.05:
                continue
            text = (segment.t or "").strip()
            if not text:
                continue
            sentences.append(
                {
                    "i": len(sentences) + 1,
                    "s": round(item.start + start, 3),
                    "e": round(item.start + end, 3),
                    "t": text,
                }
            )
    return sentences


def run_transcription(
    timeline: Timeline,
    work_dir: Path,
    options: TranscribeOptions,
    *,
    backend: TranscriptionBackend | None = None,
) -> list[dict[str, Any]]:
    """逐文件转写（带断点缓存），再合并为整场时间线。"""
    work_dir = Path(work_dir)
    transcript_dir = work_dir / "transcripts"
    transcript_dir.mkdir(parents=True, exist_ok=True)

    per_file: dict[int, list[TranscriptSegment]] = {}
    pending: list[tuple[int, Path, Path]] = []
    hit_count = 0

    for index, item in enumerate(timeline.files):
        video = Path(item.path)
        cache_path = transcript_cache_path(work_dir, video)
        cached = _load_cached_segments(cache_path, options)
        if cached is not None:
            per_file[index] = filter_segments(cached)
            hit_count += 1
            continue
        if cache_path.exists():
            info(f"[转写] 缓存参数与本次不一致，重新转写：{video.name}")
        pending.append((index, video, cache_path))

    if hit_count:
        info(f"[转写] 命中缓存 {hit_count} 个文件。")
    if not pending:
        info("[转写] 全部文件命中缓存，无需重新转写。")
    else:
        info(f"[转写] 需要转写 {len(pending)} 个文件。")
        active_backend = backend if backend is not None else FasterWhisperBackend(options)
        for index, video, cache_path in pending:
            item = timeline.files[index]
            info(
                f"[转写] 开始：{video.name}"
                f"（时长 {format_hms(item.duration)}）"
            )
            raw_segments = active_backend.transcribe(video, item.duration)
            filtered = filter_segments(raw_segments)
            _write_cache(cache_path, video, options, filtered)
            per_file[index] = filtered
            info(
                f"[转写] 完成：{video.name}，保留 {len(filtered)} 句"
                f"（过滤掉 {len(raw_segments) - len(filtered)} 句）。"
            )

    sentences = _merge_to_timeline(timeline, per_file)
    atomic_write_json(
        work_dir / "transcript.json",
        {
            "version": 1,
            "total": round(timeline.total, 3),
            "sentences": sentences,
        },
    )
    lines = [
        f"[{sentence['i']}] {format_hms(float(sentence['s']))} {sentence['t']}"
        for sentence in sentences
    ]
    atomic_write_text(work_dir / "transcript.txt", "\n".join(lines) + ("\n" if lines else ""))
    info(f"[转写] 整场合并完成：共 {len(sentences)} 句，已写入 transcript.json / transcript.txt。")
    return sentences


def load_transcript(work_dir: Path) -> list[dict[str, Any]]:
    data = read_json(Path(work_dir) / "transcript.json", None)
    if not isinstance(data, dict) or not isinstance(data.get("sentences"), list):
        raise CutterError(
            "缺少整场转写结果 transcript.json。\n"
            "请先运行：\n"
            f'    python -m lecture_cutter analyze "<场次文件夹>" --stages probe,transcribe'
        )
    return data["sentences"]
