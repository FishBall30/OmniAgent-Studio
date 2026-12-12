# OmniAgent-Studio

[English](README_EN.md) · [Model card](MODEL_CARD.md) · [Experiment log](experiments/2026-12-09.md)

[![CI](https://github.com/FishBall30/OmniAgent-Studio/actions/workflows/ci.yml/badge.svg)](https://github.com/FishBall30/OmniAgent-Studio/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

面试实战用多模态 Agent：保留视觉证据、按需裁剪与回查、受限计算、短期摘要、可持久化的长期记忆。用于本地研究与演示；尚未完成生产部署验收。

**验证状态：** 本地工具、FAISS 索引、视频抽帧、记忆持久化与 scripted 调度闭环已实测。`artifacts/demo/demo.json` 是真实工具执行记录，但控制器是显式脚本，**不是 VLM 识图能力、vLLM 性能或 BGE/CLIP 语义检索成绩**。BGE与CLIP已有另列的小规模CPU实测记录；真实VLM/vLLM链路仍待目标环境的`live_smoke`与评测。CI 徽章展示 GitHub 实际状态，不手工写 passing。

## 三行启动（Python 3.12，已进入独立虚拟环境）

```bash
pip install -r requirements.txt
python -m scripts.demo --output artifacts/demo
python app.py --mode offline
```

访问 `http://127.0.0.1:7860`，点击 **Run assistant**。默认使用仓库生成的图表；上传自有图像需要 `--mode live`。系统会展示真实裁剪结果、计算值和记忆检索记录。

![Verified Gradio offline demo screenshot](artifacts/demo/gradio-demo.jpg)

实机浏览器截图：2026-12-09，点击按钮后 `completed`，显示25%计算结果与裁剪回图；页面明确标注离线脚本模式。

![Actual locally generated chart crop](artifacts/demo/actual-crop.png)

上图由 `crop_and_zoom` 实际生成，仅用于工具链测试。

## 架构与关键取舍

```mermaid
flowchart LR
  U[图像 / 视频 / 问题] --> A[资产哈希 + SQLite 索引]
  U --> R[最多 5 次工具调用的调度器]
  W[4 轮短期记录 + 提取式摘要] --> R
  R <--> M[OpenAI 兼容 VLM / 显式离线脚本]
  R --> T[Pydantic 工具校验]
  T --> V[裁剪 / 视频重抽 / 原图回查]
  T --> C[AST 有限算术]
  T --> L[SQLite 事实版本 + FAISS]
  V --> A
  A -->|真实图像 data URL| M
  L -->|检索记录 + asset ID| R
```

| 模块 | 已实现行为 | 边界 |
|---|---|---|
| `memory/asset_store.py` | SHA-256 地址、SQLite 元数据、原子文件替换、重启后回查 | 工具只接受 opaque ID；图片 ≤20MiB/2000万像素；视频 ≤100MiB |
| `memory/working_memory.py` | 最近 4 轮；旧记录压缩为提取式文本 + asset ID | 摘要明确标为未验证记录；旧图不常驻模型上下文 |
| `memory/episodic_memory.py` | SQLite 保存事实与向量；可重建 FAISS IndexFlatIP；版本替换保留旧记录 | 相似度 >0.88 只返回候选，不自动判断矛盾或删除事实 |
| `memory/embeddings.py` | Hash 测试后端、BGE 文本后端、CLIP 图文后端 | 不同嵌入空间独立；BGE/CLIP 用余弦分数后融合 |
| `tools/registry.py` | 6 个严格 JSON Schema 工具，拒绝多余字段和隐式类型转换 | 不是通用 Python 沙箱；计算器从未调用 `eval` |
| `agent/runner.py` | 校验反馈、自修复预算、相同调用熔断、120秒请求预算、真实图片反馈 | 不请求私有思维链；证据摘要不保证模型结论正确 |

长期检索：`0.65*cosine + 0.20*exp(-0.02*age_days) + 0.15*importance`。这是起始超参数，须用检索验证集调优，不能称为普遍最优。若同时配置 CLIP，语义分数先采用 `0.7*BGE + 0.3*CLIP`；CLIP 仅比较图像向量和同一模型的文本向量。所有模型生成的记忆标记为 `verified: false`。事实替换必须显式提供同一 `fact_key` 与 `replace_id`，旧版本仍在数据库中。

## 真实模型连接

UI 与 vLLM 保持独立环境。vLLM 的 PyTorch/CUDA 组合必须按 GPU 和平台核验，本仓库不把 Windows 工具测试冒充 Linux 服务验证。`scripts/serve_vllm.sh` 默认仅监听回环地址，服务应加载 OmniTune 导出的合并模型或原基座。

```bash
# Linux GPU 环境；先按官方安装指南安装匹配版本的 vLLM。
export MODEL_PATH=/path/to/Qwen2.5-VL-3B-Instruct
bash scripts/serve_vllm.sh
# UI 环境另开终端
export VLLM_BASE_URL=http://127.0.0.1:8000/v1
python -m scripts.live_smoke --output artifacts/live-smoke.json
python app.py --mode live
```

客户端通过 JSON 决策 envelope 进行工具调度，不依赖模型原生 tool parser；每轮 JSON 仍经本地 Pydantic 校验。服务器不支持 JSON mode 时应记录兼容性错误并修复对应版本，不应静默降级成假结果。裁剪/回查产生的图像通过下一轮 user 多模态消息真实送回模型。视频采用最多4帧的局部精抽；初始视频仅传资产引用，模型调用工具后才看到帧。

**BGE/CLIP 语义模式：** 安装 `requirements-semantic.txt`；分别从官方模型卡核验许可并下载固定 revision 到本地，设置 `BGE_MODEL_PATH`、可选 `CLIP_MODEL_PATH`，运行 `python app.py --mode live --semantic --data-root .local/semantic`。不允许将已有 Hash 存储换嵌入模型后继续使用；新模型要新建存储或明确重算。可使用官方 Hugging Face 或 ModelScope 下载，记录实际仓库、commit、文件哈希；镜像只影响下载渠道，不替代来源与许可核验。

BGE和CLIP均可在CPU执行，语义检索本身不要求云GPU；当前CLIP适配器默认CPU，SentenceTransformer按其环境选择设备。本机可用RAM恢复后，已于2026-12-10运行真实BGE小模型的CPU检索诊断：12条自拟事实（替换后11条active）、8条固定查询，首位命中7/8、前三位8/8；SQLite重开与FAISS重建排序一致。模型与数据均有哈希，失败查询保留；这不是公开基准或完整Agent质量验收。详见[实测协议与原始结果](experiments/2026-12-10-memory-diagnostic.md)，复跑使用独立`requirements-semantic-cpu.txt`环境。

2026-12-12已实际加载固定revision的CLIP ViT-B/32，用两张固定图片与四条事先冻结的英语描述执行CPU诊断，两图的预期描述均排第一，重复编码一致。图像是自制图表和一张已取得的NASA动画帧；不能把2/2小例子当作检索准确率保证，也未验证中文、OCR、融合权重或数据过滤阈值。详见[模型哈希、原始分数与复现](experiments/2026-12-12-clip-diagnostic.md)。

## 测试、性能和复现

2026-12-12新增查询指令对照：同环境、同模型、同8条冻结查询，空指令Top1=7/8，固定中文指令Top1=6/8，两侧Top3均8/8。新增退化样例与既有失败均保留；默认仍为空指令，`BGE_QUERY_INSTRUCTION`仅供显式实验。前缀只用于查询；配置变化要求新建记忆存储。详见[完整对照协议、排名与局限](experiments/2026-12-12-query-instruction.md)。

2026-12-12整体验证：**56项测试通过，Ruff通过**（最新验证记录见`experiments/validation.json`）。评测明确区分缺终止事件、空文本和预算截断；两侧延迟只在共同成功ID上配对，同时保留全量失败。已有输出文件会被拒绝，防止新报告覆盖原始证据。详见[回归与失败记录](experiments/2026-12-10-benchmark-fixes.md)。

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -q
python -m scripts.benchmark requests.jsonl --output artifacts/benchmarks/vllm.json --concurrency 1
```

`requests.jsonl` 每行 `{"id":"case-001","messages":[{"role":"user","content":[{"type":"text","text":"..."},{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}]}]}`。基准测量第一块非空内容的 TTFT、总延迟与真实 usage 输出 token 吞吐；失败请求保留，不以空输出冒充成功。请用相同20条输入、相同输出预算、同一模型与精度分别跑冷/热缓存及不同并发；不得把 scripted Demo 的毫秒耗时当成模型速度。

**原生Transformers与API对照入口（尚未进行真实模型性能实测）：** 在独立模型环境安装匹配平台的Torch、`transformers==4.51.3`、Accelerate及qwen-vl-utils；命令只读取已有本地权重，不自动下载。两侧使用相同JSONL，视频统一成相同时间戳的帧图片，原生入口拒绝远程图片URL。以下`MODEL_REVISION`须替换为实际权重commit：

```bash
python -m scripts.benchmark_transformers requests.jsonl --model-path /path/to/local/model --model-id Qwen/Qwen2.5-VL-3B-Instruct --revision MODEL_REVISION --output artifacts/benchmarks/native.json --max-output-tokens 256 --warmup 1
python -m scripts.benchmark requests.jsonl --revision MODEL_REVISION --output artifacts/benchmarks/api.json --max-output-tokens 256 --warmup 1 --concurrency 1
python -m scripts.compare_benchmarks artifacts/benchmarks/native.json artifacts/benchmarks/api.json --output artifacts/benchmarks/comparison.json
```

原生流式`put/end`回调跳过prompt，分别记录首个生成token到达host的时间及首个非空解码文本时间；它没有将`TextIteratorStreamer`按词缓冲后的chunk冒充精确首token。起点在预处理前，包含图像处理和H2D，另列预处理、generate墙钟时长和真实输入/输出token数，并将回调计数与生成序列长度核对。API时间从HTTP请求开始到首个非空content chunk，含网络、排队和分块缓冲。**两者都不是CUDA事件测得的纯GPU时间，不能直接把两种TTFT相除宣称内核加速。** 对照脚本要求manifest哈希、生成配置和声明revision一致，分列指标而不制造加速比；实际模型、精度、图像processor限制、缓存、设备和输出质量仍须对齐。结果记录环境与失败/预热请求；模型加载时间单列并排除出逐请求测量。假时钟测试仅验证计时与流式边界，不构成任何模型性能证据。

`requirements.txt` 固定本次已安装的直接依赖，完整实测快照见 `experiments/environment.json`。可重新安装与功能复现不等于跨平台逐位一致；CUDA、模型 revision、服务端依赖需单独记录。Dockerfile 是 UI 离线演示镜像，尚未在本机构建验证，不包含 vLLM/GPU 权重。

## 已知限制与待完成项

- 未完成真实 vLLM 服务、CLIP 检索质量、微调权重和端到端视觉正确率验收；BGE仅完成8条自拟查询的小规模CPU诊断，不能泛化成检索质量保证；没有真实模型TTFT或吞吐结果。
- OpenCV 时间戳按 `frame_index / nominal_fps`；可变帧率视频必须另用 ffmpeg PTS 核验。解码20秒预算在帧间检查，不是恶意媒体的操作系统级硬隔离。
- 调度器采用协作式 deadline：后端返回、工具执行完成、最终结果接收与返回前均检查时间；逾期结果不交给模型或作为成功答案返回。它不能硬中断挂死的 C 库或不响应取消的工具，已经完成的文件/记忆写入也不会因超时自动回滚；trace 会标注可能已发生副作用。
- 六图上限是输入数量预算；具体视觉 token 和文字 token 仍取决于模型 processor，目标环境需核验 `max_pixels` 和上下文上限。
- 这是本地单用户 Demo。不要直接暴露公网；数据库和资产没有多租户授权、加密、保留期清理或服务端硬隔离。
- 自动记忆是候选事实。相似度不是矛盾检测器，裁剪插值不是超分辨率恢复，证据摘要也不是正确性的证明。

## 官方接口依据

- [vLLM OpenAI-compatible server](https://docs.vllm.ai/en/latest/serving/openai_compatible_server/)
- [vLLM multimodal inputs](https://docs.vllm.ai/en/latest/features/multimodal_inputs/)
- [Qwen2.5-VL-3B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)
- [Transformers4.51.3 generation / streamer接口](https://huggingface.co/docs/transformers/v4.51.3/en/internal/generation_utils)

核验日期：2026-12-09。上游文档会变化，部署时以实际安装版本和 `--help` 为准。
