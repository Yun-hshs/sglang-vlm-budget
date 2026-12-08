# 阶段 2 文件索引

阶段 2 包含两条入口。**Hybrid 服务**由 Supervisor 管理 SGLang、Web 和 ngrok。**实验**使用独立服务，按配置运行 ChartQA 回放，将原始输出写入 `results/`，经核对后把可复现的记录归档到 `reports/`。具体验收从 [README](README.md) 或 [实验状态](results/STATUS.md) 进入。

## 目录和公共文件

| 文件 | 职责 |
|---|---|
| [README.md](README.md) | 项目概览、运行入口、预算和指标口径。 |
| [STRUCTURE.md](STRUCTURE.md) | 当前逐文件索引。 |
| [.gitignore](.gitignore) | 忽略本地推理运行时、安装临时目录和 Python 头文件。 |
| [requirements.txt](requirements.txt) | 客户端、Gradio、分析工具和 CPU 测试依赖。 |
| [data/README.md](data/README.md) | 通用评测样本格式、授权及数据放置说明。 |
| [results/STATUS.md](results/STATUS.md) | 已通过、待执行的实验和相关报告。 |
| [results/experiment_register.csv](results/experiment_register.csv) | 实验状态的机器可读登记。 |

[仓库级忽略规则](../../.gitignore)负责排除原始数据、运行日志、模型权重、运行目录内的凭据和数据库。新结果随对应报告归档，保留过去的样本清单与版本配置。

## 服务入口与实现

| 文件 | 职责 |
|---|---|
| [frontend/chat_app.py](frontend/chat_app.py) | Hybrid Web API、登录、隔离会话、SQLite 历史和 NDJSON/SSE 流式响应。 |
| [frontend/chat/index.html](frontend/chat/index.html) | Hybrid 页面和会话界面骨架。 |
| [frontend/chat/chat.css](frontend/chat/chat.css) | 聊天布局与响应式样式。 |
| [frontend/chat/chat.js](frontend/chat/chat.js) | 浏览器历史、上传、渲染、取消请求与流式解析。 |
| [frontend/app.py](frontend/app.py) | 独立的 Gradio 实验客户端，支持手动切换视觉预算。 |
| [api/client.py](api/client.py) | 共用的流式客户端、消息格式、usage 和客户端耗时。 |
| [preprocessing/image_budget.py](preprocessing/image_budget.py) | 图像方向纠正、缩图、编码以及视觉预算选择。 |
| [scripts/visual_chat_stack.sh](scripts/visual_chat_stack.sh) | 启动、前台运行和操作 Supervisor。 |
| [scripts/run_visual_chat_component.sh](scripts/run_visual_chat_component.sh) | 启动受管组件，将 ngrok 发布延后到模型和认证入口就绪。 |
| [scripts/start_hybrid_on_boot.sh](scripts/start_hybrid_on_boot.sh) | 可由算力平台调用的启动入口，容器冷启动状态见部署报告。 |
| [scripts/start_visual_chat.sh](scripts/start_visual_chat.sh) | 单独启动 Hybrid Web。 |
| [scripts/start_visual_chat_ngrok.sh](scripts/start_visual_chat_ngrok.sh) | 对受登录保护的 Web 启动固定 HTTPS 隧道。 |
| [scripts/start_sglang_smoke.sh](scripts/start_sglang_smoke.sh) | 使用固定版本和隔离运行时启动 SGLang，适用于验收和实验。 |
| [deployment/launch_smoke.py](deployment/launch_smoke.py) | 校验本地模型与 SGLang 版本，组装实际推理参数。 |
| [deployment/visual_chat_engine.py](deployment/visual_chat_engine.py) | 管理推理进程组并清理退出后的 GPU worker。 |
| [deployment/visual_chat_health.py](deployment/visual_chat_health.py) | 检查模型和 Web 进程，连续失联后重启对应组件。 |
| [deployment/schedule_compare.py](deployment/schedule_compare.py) | 在引擎队列接入成本排序、老化和调度对照。 |
| [deployment/prefill_queue_features.py](deployment/prefill_queue_features.py) | 调度时采集队列特征并计算校准代价。 |
| [deployment/install_trace.py](deployment/install_trace.py) | 为固定版本的隔离运行时安装视觉 Token 观测。 |
| [deployment/install_session_trace.py](deployment/install_session_trace.py) | 安装多轮请求及批阶段计时钩子。 |
| [deployment/install_schedule_compare.py](deployment/install_schedule_compare.py) | 安装等待队列策略及特征采样钩子。 |
| [deployment/mm_trace.py](deployment/mm_trace.py) | 记录图像网格、占位符与视觉 Token。 |
| [deployment/session_trace.py](deployment/session_trace.py) | 记录请求阶段耗时、缓存与批次信息。 |
| [deployment/smoke_requests.py](deployment/smoke_requests.py) | 发送单图和双图请求并核对服务端 Token 记录。 |

## 实验、评测和分析入口

| 文件 | 职责 |
|---|---|
| [scripts/prepare_dataset.py](scripts/prepare_dataset.py) | 从准备好的通用 JSONL 确定性抽样。 |
| [scripts/capture_environment.sh](scripts/capture_environment.sh) | 记录运行环境和 GPU 信息。 |
| [scripts/run_experiments.sh](scripts/run_experiments.sh) | 运行通用延迟基准并生成汇总和图表。 |
| [benchmark/benchmark_latency.py](benchmark/benchmark_latency.py) | 通用图像预算流式基准，含预热、失败和截断记录。 |
| [benchmark/benchmark_concurrency.py](benchmark/benchmark_concurrency.py) | 并发基准入口。 |
| [benchmark/gpu_memory.py](benchmark/gpu_memory.py) | 服务主机的 GPU 设备级显存采样。 |
| [benchmark/chartqa_budget_pilot.py](benchmark/chartqa_budget_pilot.py) | ChartQA 固定样本逐题对照，联接评分和服务端图片遥测。 |
| [benchmark/chartqa_session_replay.py](benchmark/chartqa_session_replay.py) | 回放同图追问和追加图像，比较前缀命中条件。 |
| [benchmark/build_prefill_sessions.py](benchmark/build_prefill_sessions.py) | 生成图像隔离的校准及验证会话。 |
| [benchmark/chartqa_schedule_compare.py](benchmark/chartqa_schedule_compare.py) | 用固定到达轨迹回放调度对照。 |
| [evaluation/metrics.py](evaluation/metrics.py) | 通用 EM、VQA consensus、ANLS 实现。 |
| [evaluation/evaluate_vqa.py](evaluation/evaluate_vqa.py) | 对通用评测日志离线打分。 |
| [analysis/chartqa_budget_pairs.py](analysis/chartqa_budget_pairs.py) | 核查逐题配对、Token、得分变化和实际选档。 |
| [analysis/chartqa_session_cost.py](analysis/chartqa_session_cost.py) | 汇总多轮请求阶段、缓存命中和视觉批次。 |
| [analysis/chartqa_prefill_prediction.py](analysis/chartqa_prefill_prediction.py) | 拟合并验证初版 Prefill 估计器。 |
| [analysis/chartqa_prefill_signals.py](analysis/chartqa_prefill_signals.py) | 比较未缓存 Token、Ridge、本地校准和原生信号。 |
| [analysis/chartqa_schedule_compare.py](analysis/chartqa_schedule_compare.py) | 统计含排队 TTFT、用户等待、长请求与吞吐。 |
| [analysis/plot_results.py](analysis/plot_results.py) | 从通用基准实测记录生成汇总和图表。 |

[analysis](analysis/__init__.py)、[api](api/__init__.py)、[benchmark](benchmark/__init__.py)、[deployment](deployment/__init__.py)、[evaluation](evaluation/__init__.py)、[frontend](frontend/__init__.py) 和 [preprocessing](preprocessing/__init__.py) 的 `__init__.py` 标识对应的 Python 包。

## 配置与依赖

| 文件 | 职责 |
|---|---|
| [configs/model.yaml](configs/model.yaml) | 通用基准的模型与服务参数。 |
| [configs/benchmark.yaml](configs/benchmark.yaml) | 通用预算、图数、并发矩阵与采样参数。 |
| [configs/sglang-smoke.json](configs/sglang-smoke.json) | 单卡冒烟和无 Radix Cache 预算测量。 |
| [configs/sglang-session-server.json](configs/sglang-session-server.json) | 开启缓存的多轮测量服务。 |
| [configs/sglang-schedule-server.json](configs/sglang-schedule-server.json) | 持续负载调度对照的服务端参数。 |
| [configs/sglang-chat-server.json](configs/sglang-chat-server.json) | Hybrid 推理服务参数。 |
| [configs/chat-scheduling.json](configs/chat-scheduling.json) | Hybrid 的成本映射及等待老化参数。 |
| [configs/visual-chat-supervisor.ini](configs/visual-chat-supervisor.ini) | 推理、Web、隧道与健康探针的进程策略。 |
| [configs/client-macos-py314.lock.txt](configs/client-macos-py314.lock.txt) | macOS Python 3.14 客户端环境快照。 |
| [configs/sglang-linux-x86_64-py312.lock.txt](configs/sglang-linux-x86_64-py312.lock.txt) | Linux GPU Python 3.12 推理环境锁。 |
| [configs/chartqa-budget-pilot.json](configs/chartqa-budget-pilot.json) | 32 题预算先导实验。 |
| [configs/chartqa-budget-128.json](configs/chartqa-budget-128.json) | 初次 128 题的预算对照。 |
| [configs/chartqa-adaptive-v2.json](configs/chartqa-adaptive-v2.json) | 改进规则与旧规则对照。 |
| [configs/chartqa-adaptive-holdout.json](configs/chartqa-adaptive-holdout.json) | 图像独立的留出集对照。 |
| [configs/chartqa-adaptive-high-branch.json](configs/chartqa-adaptive-high-branch.json) | 长图高档及近门槛专项。 |
| [configs/chartqa-same-image-session.json](configs/chartqa-same-image-session.json) | 同图追问与新图追加的请求序列。 |
| [configs/chartqa-prefill-prediction.json](configs/chartqa-prefill-prediction.json) | 初版预测器的训练和验证协议。 |
| [configs/chartqa-prefill-signals-workload.json](configs/chartqa-prefill-signals-workload.json) | 第二批预测器的独立会话、抽样及校准协议。 |
| [configs/chartqa-prefill-local-probe.json](configs/chartqa-prefill-local-probe.json) | 校准及验证探针的 FCFS 轨迹。 |
| [configs/chartqa-schedule-compare.json](configs/chartqa-schedule-compare.json) | 短时负载调度对照。 |
| [configs/chartqa-schedule-sustained.json](configs/chartqa-schedule-sustained.json) | 持续负载调度对照。 |
| [configs/chartqa-schedule-aging-ablation.json](configs/chartqa-schedule-aging-ablation.json) | 老化阈值消融。 |
| [configs/chartqa-schedule-prefill-signals.json](configs/chartqa-schedule-prefill-signals.json) | 四类 Prefill 信号的调度对照。 |

## 实验报告与归档

| 报告 | 证据目录 |
|---|---|
| [DEPLOYMENT_SMOKE.md](reports/DEPLOYMENT_SMOKE.md) | [部署冒烟记录](reports/deployment-smoke.json)。 |
| [VISUAL_CHAT_MVP.md](reports/VISUAL_CHAT_MVP.md) | 文档内记录 Hybrid 固定入口、重启和故障恢复验收。 |
| [CHARTQA_BUDGET_PILOT.md](reports/CHARTQA_BUDGET_PILOT.md) | [32 题预算先导](reports/chartqa-budget-pilot/)。 |
| [CHARTQA_BUDGET_128.md](reports/CHARTQA_BUDGET_128.md) | [128 题预算对照](reports/chartqa-budget-128/)。 |
| [CHARTQA_ADAPTIVE_V2.md](reports/CHARTQA_ADAPTIVE_V2.md) | [改进规则对照](reports/chartqa-adaptive-v2/)。 |
| [CHARTQA_ADAPTIVE_HOLDOUT.md](reports/CHARTQA_ADAPTIVE_HOLDOUT.md) | [图像独立留出集](reports/chartqa-adaptive-holdout/)。 |
| [CHARTQA_ADAPTIVE_HIGH_BRANCH.md](reports/CHARTQA_ADAPTIVE_HIGH_BRANCH.md) | [长图专项](reports/chartqa-adaptive-high-branch/)。 |
| [CHARTQA_SESSION_COST.md](reports/CHARTQA_SESSION_COST.md) | [多轮缓存](reports/chartqa-session-cost/)。 |
| [CHARTQA_PREFILL_PREDICTION.md](reports/CHARTQA_PREFILL_PREDICTION.md) | [初版代价预测](reports/chartqa-prefill-prediction/)。 |
| [CHARTQA_SCHEDULE_COMPARE.md](reports/CHARTQA_SCHEDULE_COMPARE.md) | [短时调度](reports/chartqa-schedule-compare/)。 |
| [CHARTQA_SCHEDULE_SUSTAINED.md](reports/CHARTQA_SCHEDULE_SUSTAINED.md) | [持续负载](reports/chartqa-schedule-sustained/)。 |
| [CHARTQA_SCHEDULE_AGING_ABLATION.md](reports/CHARTQA_SCHEDULE_AGING_ABLATION.md) | [等待老化消融](reports/chartqa-schedule-aging-ablation/)。 |
| [CHARTQA_PREFILL_SIGNALS.md](reports/CHARTQA_PREFILL_SIGNALS.md) | [Prefill 信号与调度对照](reports/chartqa-prefill-signals/)。 |
| [final_report.md](reports/final_report.md) | 阶段 2 研究稿，涵盖问题、原型和后续完整实验协议。 |

归档文件按名称共用以下口径。每个路径对应单次实验或其中一组测量。

| 名称 | 职责 |
|---|---|
| `manifest.json` | 样本、图像哈希、服务版本、运行配置和实验顺序。 |
| `requests.jsonl[.gz]` | 逐请求原始结果，在较大实验中用 gzip 压缩。 |
| `summary.json` | 聚合后的质量、Token、时延或吞吐。 |
| `paired*.json` | 同题策略差异、错误变化和实际选档。 |
| `vision_batches.jsonl[.gz]` | 视觉批次时序与埋点。 |
| `predictions.jsonl`、`validation-predictions.jsonl.gz` | 验证样本的 Prefill 预测与实测。 |
| `user_wait.csv` | 按策略和会话汇总等待时间。 |
| `model.json`、`workload.json`、`queue.jsonl.gz` | 校准系数、冻结的到达工作负载、运行时排队特征。 |
| `runtime-check.txt` | 推理环境和启用原生 SPF 的核对记录。 |
| `probe-train/`、`probe-validation/`、`online/` | 同一 Prefill 实验的校准、验证和在线调度证据。 |

<details>
<summary>展开全部归档文件</summary>

- `reports/chartqa-adaptive-high-branch/` [manifest.json](reports/chartqa-adaptive-high-branch/manifest.json) · [paired-vs-high.json](reports/chartqa-adaptive-high-branch/paired-vs-high.json) · [paired-vs-medium.json](reports/chartqa-adaptive-high-branch/paired-vs-medium.json) · [requests.jsonl.gz](reports/chartqa-adaptive-high-branch/requests.jsonl.gz) · [summary.json](reports/chartqa-adaptive-high-branch/summary.json)
- `reports/chartqa-adaptive-holdout/` [manifest.json](reports/chartqa-adaptive-holdout/manifest.json) · [paired-vs-adaptive.json](reports/chartqa-adaptive-holdout/paired-vs-adaptive.json) · [paired-vs-medium.json](reports/chartqa-adaptive-holdout/paired-vs-medium.json) · [requests.jsonl.gz](reports/chartqa-adaptive-holdout/requests.jsonl.gz) · [summary.json](reports/chartqa-adaptive-holdout/summary.json)
- `reports/chartqa-adaptive-v2/` [manifest.json](reports/chartqa-adaptive-v2/manifest.json) · [paired-vs-adaptive.json](reports/chartqa-adaptive-v2/paired-vs-adaptive.json) · [paired-vs-medium.json](reports/chartqa-adaptive-v2/paired-vs-medium.json) · [requests.jsonl.gz](reports/chartqa-adaptive-v2/requests.jsonl.gz) · [summary.json](reports/chartqa-adaptive-v2/summary.json)
- `reports/chartqa-budget-128/` [manifest.json](reports/chartqa-budget-128/manifest.json) · [paired.json](reports/chartqa-budget-128/paired.json) · [requests.jsonl.gz](reports/chartqa-budget-128/requests.jsonl.gz) · [summary.json](reports/chartqa-budget-128/summary.json)
- `reports/chartqa-budget-pilot/` [manifest.json](reports/chartqa-budget-pilot/manifest.json) · [requests.jsonl](reports/chartqa-budget-pilot/requests.jsonl) · [summary.json](reports/chartqa-budget-pilot/summary.json)
- `reports/chartqa-prefill-prediction/` [manifest.json](reports/chartqa-prefill-prediction/manifest.json) · [predictions.jsonl](reports/chartqa-prefill-prediction/predictions.jsonl) · [requests.jsonl.gz](reports/chartqa-prefill-prediction/requests.jsonl.gz) · [summary.json](reports/chartqa-prefill-prediction/summary.json) · [vision_batches.jsonl.gz](reports/chartqa-prefill-prediction/vision_batches.jsonl.gz)
- `reports/chartqa-prefill-signals/` [model.json](reports/chartqa-prefill-signals/model.json)
- `reports/chartqa-prefill-signals/online/` [manifest.json](reports/chartqa-prefill-signals/online/manifest.json) · [requests.jsonl.gz](reports/chartqa-prefill-signals/online/requests.jsonl.gz) · [summary.json](reports/chartqa-prefill-signals/online/summary.json) · [user_wait.csv](reports/chartqa-prefill-signals/online/user_wait.csv)
- `reports/chartqa-prefill-signals/probe-train/` [manifest.json](reports/chartqa-prefill-signals/probe-train/manifest.json) · [requests.jsonl.gz](reports/chartqa-prefill-signals/probe-train/requests.jsonl.gz)
- `reports/chartqa-prefill-signals/probe-validation/` [manifest.json](reports/chartqa-prefill-signals/probe-validation/manifest.json) · [requests.jsonl.gz](reports/chartqa-prefill-signals/probe-validation/requests.jsonl.gz)
- `reports/chartqa-prefill-signals/` [queue.jsonl.gz](reports/chartqa-prefill-signals/queue.jsonl.gz) · [runtime-check.txt](reports/chartqa-prefill-signals/runtime-check.txt) · [validation-predictions.jsonl.gz](reports/chartqa-prefill-signals/validation-predictions.jsonl.gz) · [workload.json](reports/chartqa-prefill-signals/workload.json)
- `reports/chartqa-schedule-aging-ablation/` [manifest.json](reports/chartqa-schedule-aging-ablation/manifest.json) · [requests.jsonl.gz](reports/chartqa-schedule-aging-ablation/requests.jsonl.gz) · [summary.json](reports/chartqa-schedule-aging-ablation/summary.json) · [user_wait.csv](reports/chartqa-schedule-aging-ablation/user_wait.csv)
- `reports/chartqa-schedule-compare/` [manifest.json](reports/chartqa-schedule-compare/manifest.json) · [requests.jsonl.gz](reports/chartqa-schedule-compare/requests.jsonl.gz) · [summary.json](reports/chartqa-schedule-compare/summary.json)
- `reports/chartqa-schedule-sustained/` [manifest.json](reports/chartqa-schedule-sustained/manifest.json) · [requests.jsonl.gz](reports/chartqa-schedule-sustained/requests.jsonl.gz) · [summary.json](reports/chartqa-schedule-sustained/summary.json) · [user_wait.csv](reports/chartqa-schedule-sustained/user_wait.csv)
- `reports/chartqa-session-cost/` [manifest.json](reports/chartqa-session-cost/manifest.json) · [requests.jsonl](reports/chartqa-session-cost/requests.jsonl) · [summary.json](reports/chartqa-session-cost/summary.json) · [vision_batches.jsonl](reports/chartqa-session-cost/vision_batches.jsonl)

</details>

## 测试与答辩

| 文件 | 职责 |
|---|---|
| [tests/test_analysis.py](tests/test_analysis.py) | 通用实验汇总和缺失值处理测试。 |
| [tests/test_budget.py](tests/test_budget.py) | 图片预处理与预算规则测试。 |
| [tests/test_client.py](tests/test_client.py) | 流式事件和用量解析测试。 |
| [tests/test_metrics.py](tests/test_metrics.py) | 通用评分器测试。 |
| [tests/test_schedule_compare.py](tests/test_schedule_compare.py) | 队列策略、等待老化和原生 SPF 切换测试。 |
| [slides/README.md](slides/README.md) | 当前汇报要点及早期答辩稿的用途。 |
| [slides/deck_content.json](slides/deck_content.json) | 早期答辩的单一结构化源，含讲者备注。 |
| [slides/build_deck.mjs](slides/build_deck.mjs) | 从结构化稿件重建 PPTX 和预览。 |
| [slides/output/defense.pptx](slides/output/defense.pptx) | 可编辑的早期答辩稿。 |
