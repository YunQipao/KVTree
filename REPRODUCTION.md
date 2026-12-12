# KVPath 复现记录

## 官方复现 · BLOCKED

核查日期 2026-12-13（Asia/Shanghai）。[arXiv 版本记录](https://arxiv.org/abs/2611.16072) 当前公开 v1（2026-11-11 UTC），正文许可 CC BY 4.0。[官方 GitHub](https://github.com/luoxuan-cs/KVPath) 页面为空，commits API 返回 HTTP 409，无可固定代码提交。[HF 文件树](https://huggingface.co/xuan-luo/KVPath/tree/main) 与 API 一致，revision `38a0ed3a0ac3b7a3f9ffdde1c9e400967a83d334` 仅有 `.gitattributes`，已使用存储 0 字节。作者个人页面指向同一资源。未找到另行发布的官方评估脚本、原始评估样本清单或完整 checkpoint。

[OpenReview 原始 forum](https://openreview.net/forum?id=YeJfe5W0RD) 的正文、PDF 和 API 受到挑战，正式录用、作者回复与原始版本历史未核实。现有 [审稿镜像](https://acceptodds.com/papers/iclr2027-37607) 列为 ICLR 2027 审稿，评语描述连续层组内共享 alpha 基底与 Concat/Residual，后者逐层累加低维更新。它是早期分组的次级证据。后来的 arXiv v1 发布稿描述全深度单路径 Residual 与 Rolling。

## 作者报告 · arXiv v1

[Table 1 与 §3.1–3.2](https://arxiv.org/html/2611.16072v1#S3) 使用 98,710,016 参数、12 层、hidden 512、8 Q heads、4 KV heads、head dimension 64。CLA 两层一组，CLA/Res/Roll 的近期窗口为 32（含当前 token）。KVPath delta 宽 16。SwiGLU 中间宽度按方法调节，追求总参数量严格匹配。FineWeb-Edu + GPT-2 BPE 从 2K/10B tokens 预训练，再各用 1B tokens 扩展 8K 与 32K，总 12B。RoPE base 1e6，AdamW。下列 Avg. PPL 为作者对 C4、FineWeb-Edu、Wikipedia、PG-19 的数据集 PPL 均值。

| 结构 | 2K PPL / KV | 8K PPL / KV | 32K PPL / KV |
|---|---:|---:|---:|
| GQA | 30.94 / 100% | 29.37 / 100% | 29.04 / 100% |
| CLA | 30.49 / 50.78% | 28.82 / 50.20% | 28.44 / 50.05% |
| ResGQA | 30.05 / 32.81% | 28.46 / 31.64% | 28.03 / 31.35% |
| RollGQA | 30.91 / 32.81% | 29.31 / 31.64% | 28.89 / 31.35% |

ResGQA 的全局 K/V 为前一层状态加当前的独立可学习上投影，局部与全局共用 Q。RollGQA 逐层替换最老的窄 Q/K/V 槽位，局部 Q/K/V 仍可独立表达。RollGQA 避免残差上投影，代价是有限槽位覆盖。ResGQA 在 Table 1 的三个长度取得更低的平均 PPL。论文只将 RollGQA 扩至 606.41M、约 56B tokens，并报告零样本下游结果。没有同规模 ResGQA 对照。

原论文 GQA 6,144 KV 元素/token，Res/Roll 全局 1,920，外加短窗。用作者的全窗额外项 `32 × 6,144` 得到 32,768 token 时 `(1,920 × 32,768 + 32 × 6,144)/(6,144 × 32,768) = 31.3477%`。真实实现可共享根和已存在的局部存储，字节还受 dtype 和存储分配影响。MLA 则按内容 latent、每层位置 key 和窗口计量，论文报告 32K Res/Roll 均为 MLA 的 45.10%。

Table 5 测试 delta 8/16/32，跨长度平均 KV 比例 20.48%/31.93%/54.85%。作者报告的质量随宽度不同而非严格单调。论文 §4 明确没有专用高性能 kernel，也没有吞吐对照。31.35% 描述理论缓存表示大小。

## 本项目独立实现

`src/models/native.py` 实现 Standard GQA、局部窗口 CLA、ResGQA。约 1.3M 参数，WikiText-2 字节级 token、128 训练上下文，固定 FFN 和近似匹配总参数两个配置。ResGQA 的累积在 pre-RoPE 坐标执行，重建 K 后按绝对位置施加 RoPE。近期/远程集合用独立掩码并在同一 SDPA softmax 中归一化。窗口根层和 CLA 偶数层按表示等价省去重复缓存；持续缓存保留下一 token 需要的 W−1 个局部历史项。紧凑与完整物化的对照对同一 checkpoint 执行，较旧的本地窗口状态按需释放。PyTorch 实现的密集注意力与张量拼接带来临时工作空间。Rolling 与 MLA 未执行。

- Official Reproduction 和 Official Checkpoint Evaluation 均因官方资源缺失受阻。
- Independent Reimplementation 验证论文发布稿的 ResGQA 核心机制，原始语料、tokenizer、规模和训练预算有差异。
- Reduced-scale Replication 的数据和实验口径见 BENCHMARKS.md。训练结果是小规模字节 LM 的证据。
- Random-weight System Benchmark 单独记录相同随机权重的缓存等价性、实际缓存字节与本机延迟。
