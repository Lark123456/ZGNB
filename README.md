# 直播录像「教学内容」自动提取与剪辑工具

针对系列教学直播录播（每场 4～7 小时、按约 1 小时切分成多个文件）的命令行工具：
自动转写语音、用大模型判断教学/闲聊/调试、生成剪辑清单，再用 ffmpeg 输出一个带章节标记的浓缩版 MP4，
同时提供可追溯的时间对照表和「被剔除片段」抽查报告。

- 平台：Windows 10/11 + PowerShell，Python 3.10+
- 转写：faster-whisper，默认 `large-v3-turbo`，可在 6GB 显存（GTX 1660 Ti）上以 `int8_float16` 运行
- 判断：默认 Anthropic SDK，也支持任意 OpenAI 兼容接口
- 剪辑：NVENC 硬件编码（默认）/ x264 软件编码 / 直接复制（copy）

## 处理流程

```text
场次文件夹（part1.mp4, part2.mkv, ... 按自然顺序首尾相接）
        │
        │ ① probe：ffprobe 读时长，累加得到整场时间线
        ▼
_work/timeline.json
        │
        │ ② transcribe：faster-whisper 逐文件转写，逐文件落盘缓存
        ▼
_work/transcript.json + transcript.txt（统一为整场时间）
        │
        │ ③ judge：按约 240 秒切窗口，大模型并发判断 teach/chat/tech
        ▼
_work/judge_<哈希>.json
        │
        │ ④ plan：合并教学段 + 沉默演示保护（关键帧画面活跃度）
        ▼
_work/plan.json + plan.txt + removed.txt
        │
        │ ⑤ cut：按文件切片 → concat 拼接 → 写入章节
        ▼
_work/<场次名>_condensed.mp4 + <场次名>_condensed_index.txt
```

「沉默演示保护」用于主播安静操作屏幕的片段：转写里几乎没有字，但画面持续变化。
工具会在非教学时间段里找「每分钟字数很低」的长候选，只解码关键帧计算画面活跃度，达到阈值的作为
「操作演示」保留，避免把真正的演示剪掉。

## 项目结构

```text
.
├─ pyproject.toml
├─ README.md
├─ .gitignore
├─ src/lecture_cutter/
│  ├─ __init__.py
│  ├─ __main__.py          # python -m lecture_cutter
│  ├─ cli.py               # 命令行、批处理、阶段编排、中文错误处理
│  ├─ timeline.py          # 自然排序、ffprobe、时间线、split_by_files
│  ├─ transcribe.py        # 转写后端接口 + faster-whisper 实现 + 过滤与合并
│  ├─ judge.py             # 窗口切分、提示词、容错解析、LLM 后端与缓存
│  ├─ plan.py              # 剪辑清单、沉默演示保护、plan.txt/removed.txt
│  ├─ activity.py          # 关键帧画面活跃度与 activity.json
│  ├─ cut.py               # 切片、concat、章节、index.txt
│  └─ utils.py             # 控制台、日志、原子写盘、ffmpeg 封装
└─ tests/                  # pytest：单元 + 合成视频集成测试
```

## Windows 安装

以下命令都在 PowerShell 中执行。

### 1. Python 3.10+

```powershell
winget install Python.Python.3.12
```

安装后关闭并重新打开 PowerShell，确认：

```powershell
python --version
```

### 2. ffmpeg / ffprobe

```powershell
winget install Gyan.FFmpeg
```

重新打开 PowerShell，确认两个命令都可用：

```powershell
ffmpeg -version
ffprobe -version
```

工具启动时会检查，如果找不到会给出中文安装提示并退出，不会抛 traceback。

### 3. 安装本项目

在项目根目录（本 README 所在目录）执行：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
```

需要 OpenAI 兼容后端时：

```powershell
pip install -e ".[openai]"
```

开发/测试：

```powershell
pip install -e ".[dev]"
```

安装后可以用 `python -m lecture_cutter ...`，也可以直接用 `lecture-cutter ...`。

### 4. CUDA 运行库（GPU 转写）

如果使用 `--device cuda`（默认），建议先安装 pip 版 CUDA 运行库：

```powershell
pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
```

工具启动转写时会自动找到 `site-packages/nvidia/*/bin`，同时调用 `os.add_dll_directory`
并加入 `PATH`，不需要手动配置 DLL 路径。

也可以选择安装 CUDA Toolkit 12.x + cuDNN 9，但 pip 版更省事。

想先验证流程是否能跑通，可以加 `--device cpu`（很慢，但不需要显卡）。

### 5. 设置大模型 API Key

默认使用 Anthropic：

```powershell
# 仅当前 PowerShell 窗口有效
$env:ANTHROPIC_API_KEY="sk-ant-..."

# 永久写入用户环境变量（设置后需重新打开终端）
[Environment]::SetEnvironmentVariable("ANTHROPIC_API_KEY","sk-ant-...","User")
```

使用 OpenAI 兼容接口时（配合 `--llm-base-url`）：

```powershell
$env:CUTTER_API_KEY="sk-..."
# 或者：$env:OPENAI_API_KEY="sk-..."
```

也可以把 Key 写进项目根目录的 `.env` 文件（该文件已被 `.gitignore` 忽略）：

```text
ANTHROPIC_API_KEY=sk-ant-...
```

CLI 启动时会自动读取当前目录和项目根目录的 `.env`，不会覆盖已存在的环境变量，
也不会把内容写入日志或缓存。

模型名优先级：`--llm-model` > 环境变量 `CUTTER_MODEL` > 内置默认值
（Anthropic 默认 `claude-haiku-5-5`，OpenAI 兼容接口默认 `gpt-4o-mini`）。

API Key 只从环境变量（或本地 `.env`）读取，**不会写入代码、日志或任何缓存文件**。

## 快速上手

### 单场：分析 + 剪辑

```powershell
# 1) 分析：probe -> transcribe -> judge -> plan
python -m lecture_cutter analyze "G:\录像\第01场" --subject "Python 数据分析入门"

# 2) 剪辑：生成浓缩版
python -m lecture_cutter cut "G:\录像\第01场"
```

`cut` 第一次可以先指定软件编码，兼容性最好：

```powershell
python -m lecture_cutter cut "G:\录像\第01场" --encoder x264 --out-dir "G:\成片"
```

默认工作目录和成片输出都在 `<场次文件夹>\_work\` 下；用 `--out-dir` 可以把成片放到其他目录。
需要把缓存集中放到另一个磁盘时，`analyze` 和 `cut` 都可使用 `--work-dir` 指定根目录，
实际工作目录为 `<根目录>\<场次名>`；同一场次的 analyze 与 cut 必须使用相同设置。

```powershell
python -m lecture_cutter analyze "G:\录像\第01场" --work-dir "G:\剪辑缓存"
python -m lecture_cutter cut "G:\录像\第01场" --work-dir "G:\剪辑缓存" --clean-clips
```

`--clean-clips` 默认关闭；加上后，只有成片生成、时长读取、对照表写入成功，且成片时长与
切片累计时长无明显偏差时才删除该场次的 `clips\` 目录，其他缓存、plan、章节文件和成片都会保留。
无法读取成片时长或时长差异明显时不会清理切片；清理失败也不会影响已完成的成片。

### 批处理

```powershell
python -m lecture_cutter analyze "G:\录像" --batch --subject "Python 数据分析入门"
```

根目录下每个包含视频的子文件夹被视为一个场次；以下划线 `_` 开头的文件夹会被忽略。
批处理配合 `--work-dir` 时，每个场次分别使用 `<工作根目录>\<场次名>`，不会共用缓存。
批处理只用于 `analyze`。剪辑可以逐个场次运行，例如：

```powershell
Get-ChildItem "G:\录像" -Directory |
  Where-Object { $_.Name -notlike "_*" } |
  ForEach-Object {
    python -m lecture_cutter cut $_.FullName --encoder x264 --out-dir "G:\成片"
  }
```

### 分阶段运行（适合夜里只做转写）

```powershell
# 只做时间线和转写
python -m lecture_cutter analyze "G:\录像\第01场" --stages probe,transcribe

# 第二天只做判断
python -m lecture_cutter analyze "G:\录像\第01场" --stages judge --subject "..."

# 只重跑剪辑清单（改 merge-gap / min-len 等参数时）
python -m lecture_cutter analyze "G:\录像\第01场" --stages plan --subject "..." --merge-gap 60
```

阶段实际执行顺序固定为 `probe -> transcribe -> judge -> plan`，`--stages` 只是选择要跑哪些阶段。
只要包含 `judge` 或 `plan`，`--subject` 必填。

所有阶段都会复用已有缓存：

- 中断后重跑，不会重复转写已完成的文件
- 已成功判断的窗口不会重复请求；失败/解析失败的窗口下次会自动重试
- 已存在的切片直接复用（文件名包含源路径、起止时间、编码方式和 cq 的哈希）
- 只改 `--merge-gap` 等清单参数时，只重新生成 plan，不重新转写、不请求大模型

## 输出文件说明

每个场次的工作目录（默认 `<场次>\_work`，指定 `--work-dir` 时为 `<根目录>\<场次名>`）：

| 文件 | 说明 |
| --- | --- |
| `timeline.json` | 视频文件顺序、每个文件时长、在整场时间线上的起点、总时长 |
| `transcripts/<主干>_<大小>.json` | 每个视频文件的转写缓存（含过滤后的句子与置信度） |
| `transcript.json` / `transcript.txt` | 合并后的整场转写，时间统一为整场秒数 |
| `judge_<哈希>.json` | 大模型判断缓存，哈希由「模型名 + subject + 窗口秒数」决定 |
| `activity.json` | 画面活跃度缓存，方便校准阈值 |
| `plan.json` | 最终剪辑清单：`total`、`kept`、`ranges[{s,e,topic,demo}]` |
| `plan.txt` | 人类可读清单：每段整场时间、对应文件和文件内时间、时长、主题 |
| `removed.txt` | 被剔除的 ≥30 秒片段及一句话概括，用于抽查误删 |
| `clips/` | 按文件拆分后的切片；`cut --clean-clips` 成功后删除 |
| `concat.txt` / `chapters.ffmeta` | 拼接清单与章节元数据 |
| `<场次名>_condensed.mp4` | 浓缩版视频（默认在工作目录，可用 `--out-dir` 改） |
| `<场次名>_condensed_index.txt` | 浓缩版时间与原始时间的对照表 |

`transcript.json` 的结构保持稳定，方便后续扩展：

```json
{
  "version": 1,
  "total": 18342.5,
  "sentences": [
    {"i": 1, "s": 3.2, "e": 8.7, "t": "……"}
  ]
}
```

`plan.json`：

```json
{
  "total": 18342.5,
  "kept": 7200.0,
  "ranges": [
    {"s": 12.0, "e": 630.0, "topic": "数据清洗 / 缺失值处理", "demo": false}
  ]
}
```

`plan.txt` 与 `removed.txt` 都是 UTF-8，可以直接用记事本或 VS Code 打开。

> 说明：MP4 的章节在 `ffprobe` 中会显示为一条 `bin_data` 数据流，这是正常的；
> 用支持章节的播放器（PotPlayer、VLC 等）可以看到章节标题。

## 参数调节指南

先看 `plan.txt`、`removed.txt` 和控制台输出，再调整参数。

### `--merge-gap`（默认 90 秒）

两个保留段之间的间隔不超过该值时合并。调大可以避免成片频繁跳切，但会把中间的短闲聊也带进来；
调小则保留更多间隔，但可能产生很多很短的片段。

- 看 `plan.txt`：如果相邻两段之间只差一两分钟、主题相近，可以调大。
- 看 `removed.txt`：如果被剔除的大多是「几分钟的闲聊」，说明判断正常；如果被剔除里有教学，先检查 `judge`。

### `--min-len`（默认 60 秒）

短于该时长的保留段会被丢弃，并在 `removed.txt` 中标记为「教学片段(过短被舍)」。
如果发现很多有用的一句话知识点消失，可以调小到 30～45 秒；
如果成片太碎，可以调到 90～120 秒。

### `--pad-before` / `--pad-after`（默认 6 / 8 秒）

每段前后补的余量，避免话说到一半被切断。补余量后如果两段重叠会自动合并。
成片开头/结尾如果经常缺半句话，可以适当调大。

### `--max-internal-gap`（默认 120 秒）

同一段教学内部，相邻两句间隔超过该值就断开，把这段空白交给「沉默演示保护」判断。
如果老师讲课时经常停下来让学生思考/操作，可以调大；如果希望严格贴合语音，可以调小。

### 沉默演示保护

- `--sparse-cpm`（默认 60）：每分钟字数低于该值的块视为「几乎没说话」。
- `--activity-min-span`（默认 90 秒）：连续稀疏块合并后，至少这么长才作为候选。
- `--activity-min`（默认 0.35）：画面活跃度阈值。候选的关键帧中，
  相邻帧像素差大于 20 的像素占比大于 0.3% 才算「有变化」；活跃度 = 有变化的关键帧对数 / 总对数。
- `--activity-crop`：只看屏幕区域。例如右下角有摄像头小窗/弹幕，可以裁掉：

  ```powershell
  --activity-crop "iw-320:ih-180:0:0"
  ```

  也接受完整的 `crop=...` 表达式。注意 crop 表达式里的逗号要和 ffmpeg 滤镜分隔符一起转义。

控制台会为每个候选打印：

```text
[演示候选] 0:52:10-1:08:30 画面活跃度 0.62（阈值 0.35，保留）
[演示候选] 1:20:00-1:33:00 画面活跃度 0.04（阈值 0.35，丢弃）
```

`activity.json` 里保存了每个候选的活跃度，方便对比不同 `--activity-crop` 的效果。
如果真正的演示被丢弃，优先调低 `--activity-min`（例如 0.20）或调整 crop；
如果闲聊/静止画面被误留，调高阈值或调低 `--sparse-cpm`。

### 判断窗口

- `--window`（默认 240 秒）：窗口越小，判断越细，但请求数越多；越大越快，但边界更粗。
- `--workers`（默认 4）：并发请求数。遇到限流/超时可以降到 1～2。

### 转写

- `--language`：默认 `zh`；`auto` 表示自动检测。
- `--prompt`：术语表/初始提示词。中文默认使用「以下是普通话的句子。」。
  专业术语多时可以传入自己的词表，例如 `--prompt "以下是关于 Kubernetes 的普通话讲解。"`。
- `--whisper-model`：默认 `large-v3-turbo`；显存不足可换 `medium` / `small`。
- `--device cpu`：不依赖 CUDA，速度慢。
- `--beam 1`：默认贪心解码，速度最快；追求准确可以调到 5（明显变慢）。

### 编码与画质

- `--encoder nvenc`（默认）：GTX 1660 Ti 的硬件编码，速度快。
- `--encoder x264`：软件编码，兼容性最好；NVENC 不可用时会提示改用这个。
- `--encoder copy`：不重编码，最快，但切片只能从关键帧开始，时间可能有偏差。
- `--cq`（默认 23）：NVENC 的 cq 或 x264 的 crf，数值越小画质越好、文件越大。

## 断点续跑与缓存

- 转写缓存按「文件名主干 + 文件大小」命名；如果修改了 `--whisper-model`、`--language`、
  `--prompt`、`--beam`，缓存参数不一致会自动重新转写该文件。
- 判断缓存按「模型名 + subject + 窗口秒数」区分。修改 `--subject` 或模型会创建新的缓存文件，
  不会误用旧判断。只重跑 `plan` 时，请保持 `--subject`、`--llm-model`、`--window` 与
  `judge` 时一致，否则会找不到对应的判断缓存。
- 切片名包含源文件、时间、编码方式和 cq，换编码方式不会误用旧切片。
- 场次文件夹移动或盘符变化后，只要文件名、大小和时长仍与缓存匹配，就会复用时间线，
  并自动把 `timeline.json` 中的 `path` 更新为当前文件的绝对路径，无需重新 probe 或转写。
- judge 窗口键包含当前窗口文本的 SHA1 前 8 位；重新转写导致文本变化后，旧窗口判断不会被采用。
- Ctrl+C 中断后，重新运行同一条命令即可。已经写盘的缓存和切片会被复用；
  正在写一半的临时文件（`.tmp` / `.part`）不会被视为有效结果。
- 想强制重做某个阶段：删除对应缓存或 `_work` 下相应文件后重跑（谨慎操作）。

## 常见报错排查

### 找不到 ffmpeg / ffprobe

```powershell
winget install Gyan.FFmpeg
```

安装后必须重新打开 PowerShell，确保 `ffmpeg -version` 和 `ffprobe -version` 都能运行。

### CUDA 库找不到 / 转写预热失败

典型错误包含 `cudnn`、`cublas`、`DLL load failed`。按提示执行：

```powershell
pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
```

或安装 CUDA Toolkit 12.x + cuDNN 9。仍然不行时，先用 `--device cpu` 验证流程：

```powershell
python -m lecture_cutter analyze "..." --stages probe,transcribe --device cpu
```

### NVENC 不可用

如果 `cut` 报 NVENC 初始化失败，改用软件编码：

```powershell
python -m lecture_cutter cut "..." --encoder x264
```

`copy` 模式适合只想快速拼接、不介意关键帧对齐的场景。

### API 额度 / 模型名错误

- `401/403`：检查 API Key 是否设置、是否过期、账户是否有额度。
- `404 model not found`：检查 `--llm-model` 或 `CUTTER_MODEL` 是否为该服务商当前可用的模型名。
- 大量窗口失败：先降低 `--workers`，检查网络/代理；失败的窗口不会写缓存，下次运行会自动重试。
- 只想先用占位方式跑通流程：可以跳过 judge，`--stages plan` 会把所有句子按 teach 保留。

### 剪辑清单为空 / 成片太短

- 检查 `transcript.txt` 是否正常识别。
- 检查 `judge_<哈希>.json` 是否包含有效窗口。
- 适当调小 `--min-len`、调大 `--merge-gap`。
- 如果教学主要靠画面演示，调低 `--activity-min` 或检查 `--activity-crop`。

### 拼接失败

通常是各分段视频的分辨率、帧率、音频采样率不一致。可以：

1. 改用 `--encoder x264` 重新切片；
2. 检查是否混入了不同来源的视频文件；
3. 用 `ffprobe` 查看各文件参数是否一致。

### 中文乱码

工具启动时会把 stdout/stderr 重设为 UTF-8。若仍有乱码，可在 PowerShell 执行：

```powershell
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONIOENCODING="utf-8"
```

## 测试

```powershell
pip install -e ".[dev]"
pytest
```

- 单元测试不需要 GPU、网络和 ffmpeg。
- 集成测试用 ffmpeg 的 `lavfi` 现场生成合成视频（`testsrc2` 持续变化、`color` 静止，
  关键帧间隔 2 秒，带正弦音频），测试 plan、沉默演示保护和 cut。
- 没有 ffmpeg 时相关用例自动跳过；NVENC 不可用时 NVENC 用例自动跳过。
- 转写与大模型调用都通过后端接口注入 mock，不会访问网络。

## 设计说明与已知限制

- 所有默认值按需求文档实现：`--merge-gap 90`、`--min-len 60`、`--pad-before 6`、
  `--pad-after 8`、`--max-internal-gap 120`、`--sparse-cpm 60`、`--activity-min-span 90`、
  `--activity-min 0.35`、`--window 240`、`--workers 4`、`--cq 23`。
- 浓缩版默认输出到 `_work`；如果希望成片和原始视频放在一起，使用 `--out-dir`。
- `copy` 模式的切片使用 MKV 容器（兼容性更好），最终拼接仍输出 MP4。
- 判断失败或未被任何窗口覆盖的句子一律按 `teach` 保留，宁可多留，不漏教学内容。
- 不做 GUI、云端部署、逐帧 OCR/多模态看图、字幕文件生成，也不做跨场次主题去重；
  `transcript.json` 的结构保持稳定，后续可以在其上扩展。
