# 阶段 2 · Hybrid

Hybrid 在单张 RTX 5090 上用 SGLang 运行 Qwen2.5-VL-7B-Instruct，支持登录、用户会话隔离、多图追问和流式回答。阶段 2 研究两个问题：一个请求需要看多少图像细节，多个请求同时到达时谁先执行。

[在线演示](https://hybrid.hybrid-visual-assistant.workers.dev/login) · [部署与启动](reports/VISUAL_CHAT_MVP.md) · [答辩 PPT](slides/output/hybrid-course-defense.pptx) · [阶段 1 基础作业](../phase1-assistant/README.md)

## 视觉 Token 预算

按题目类型和图像尺寸选择分辨率，保留读数、差值和多系列比较所需的细节。预算控制输入像素，结果记录服务端实际视觉 Token。在独立的 128 题 ChartQA 留出集上，加入低中间档后，平均视觉 Token 从固定中档的 562.1 降到 434.1（减少 22.8%），答对题数从 112 降到 111。

| 策略 | 准确率 | 平均视觉 Token | TTFT P50 |
|---|---:|---:|---:|
| 固定中档 | 87.50% | 562.1 | 96.8 ms |
| 现有自适应 | 83.59% | 318.4 | 62.5 ms |
| 加入低中间档 | 86.72% | 434.1 | 87.2 ms |

[已发布的预算对照脚本](benchmark/chartqa_budget_pilot.py) · [自适应规则复现](reports/CHARTQA_ADAPTIVE_V2.md) · [低中间档与并发实测摘要](slides/PHASE2_DEFENSE_ONE_PAGE.md)

## 代价感知调度

同图追问可以复用历史前缀，追加新图则增加 Prefill 工作量。Hybrid 按估计未缓存 Token 数为请求排序，等待满 100 ms 的请求进入优先组，组内按到达顺序处理。

在固定中档、同一持续负载轨迹下，FCFS、纯代价优先和加入 100 ms 老化的含排队 TTFT P95 分别为 **2.004、3.036、1.976 秒**。加入老化后，长请求的最长等待从纯代价优先的 4.195 秒降到 1.868 秒。该结论限于这条实测轨迹。

[调度实现](deployment/schedule_compare.py) · [同图追问与缓存命中](reports/CHARTQA_SESSION_COST.md) · [老化阈值消融与复现](reports/CHARTQA_SCHEDULE_AGING_ABLATION.md) · [代价预测器与在线排序对照](reports/CHARTQA_PREFILL_SIGNALS.md)

## 目录速查

| 找什么 | 位置 |
|---|---|
| 选档与图像处理 | `preprocessing/` |
| 在线服务与调度 | `frontend/`、`deployment/` |
| 复现实验 | `configs/` 保存参数，`benchmark/` 回放请求，`scripts/` 提供启动入口 |
| 核查数据 | `reports/` 保存各次实测报告与逐请求归档，[实验登记表](results/experiment_register.csv) 标注运行状态 |
| 答辩材料 | [一页汇报](slides/PHASE2_DEFENSE_ONE_PAGE.md)、[完整 PPT](slides/output/hybrid-course-defense.pptx) |
