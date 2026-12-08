# 阶段 2 汇报与答辩材料

## 当前汇报

- **系统**：Hybrid 在单张 RTX 5090 上运行 SGLang 和 Qwen2.5-VL-7B-Instruct，提供多用户隔离、多图多轮对话和流式回答。
- **优化**：按估计未缓存 Token 进行调度，并为等待满 100 ms 的请求提高优先级。小规模持续负载对照中，含排队的 TTFT P95 为 1.80 秒。[调度实测](../reports/CHARTQA_PREFILL_SIGNALS.md)
- **实测**：ChartQA 核对服务端视觉 Token，比较预算、质量和延迟。公开服务通过登录、历史恢复、服务重启及组件故障验收。[预算实测](../reports/CHARTQA_BUDGET_128.md) · [部署验收](../reports/VISUAL_CHAT_MVP.md)

常见追问可以围绕两个指标解释。像素档位通过缩图影响输入，视觉 Token 由服务端网格实测。客户端 TTFT 包括网络和排队等环节，Prefill 则单独计时。公平对照固定模型、样本和解码参数，预热并重复测量，同时统计失败和截断。

## 早期答辩稿

[可编辑 PPTX](output/defense.pptx)保留早期研究方案和逐页讲者备注。[结构化稿件](deck_content.json)同样包含内容和备注，可用 [构建脚本](build_deck.mjs) 从仓库根目录重建。构建需要可用的 `@oai/artifact-tool` 和 PingFang SC 字体。该稿件早于 GPU 实测，汇报当前进度时使用上方实测结果。
