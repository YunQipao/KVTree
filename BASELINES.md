# Phase 2 实验基线

## Baseline list

清单冻结于 2026-12-13（Asia/Shanghai），早于实验配置与运行。路线 A 使用冻结 checkpoint，路线 B 从相同初始化分布学习原生架构。论文结果见 REPRODUCTION.md。实测按证据类别另登记。

### 路线 A · 五种正式竞争对象

| 方法与原始出版物 | 机制与入选理由 | 官方实现、支持与执行方式 |
|---|---|---|
| [AQUA-KV / Cache Me If You Must](https://proceedings.mlr.press/v267/shutova25a.html)，ICML 2025 | 前层重建 K 预测当前 K，当前 K 与前层重建 V 预测 V，HIGGS 量化残差。最直接的预测压缩对照，BellowsKV 和 LowRAM 比较或讨论此路线 | [Apache-2.0](https://github.com/goodevening13/aquakv/tree/e744183f2f3a4a90381f20a6975456871fd1ae29)，`train_predictors.py`、`aquakv/`。官方示例 Llama-3.2-3B，torch 2.5–2.6 / Transformers 4.46–4.48。难度高，需模型独立校准及 CUDA 路径验证。官方运行待验证 |
| [xKV / Aligned Singular Vector Extraction](https://proceedings.mlr.press/v306/chang26d.html)，ICML 2026 | 历史序列上分组联合 SVD，汇集多个层的主导奇异子空间，SR 可选检索并选择性重建。与跨层共享低秩直接竞争，BellowsKV 在官方代码中使用 xKV harness | [官方代码](https://github.com/abdelfattah-lab/xKV/tree/05d91ecb0d698279aa4220fda5d7a5108036d692)，`evaluate/eval_acc.py`。官方示例 Llama-3.1-8B，FlashAttention 2、MInference 子模块。推理时按序列拟合，无预训练。难度高，官方运行待验证 |
| [MiniCache / KV Cache Compression in Depth Dimension](https://proceedings.neurips.cc/paper_files/paper/2024/hash/fd0705710bf01b88a60a3d479ea341d9-Abstract-Conference.html)，NeurIPS 2024 | 深半区邻层共享球面插值方向、保留长度及差异 token。较早工作，BellowsKV 官方 LongBench 比较和 xKV 官方 harness 仍使用 | [代码入口](https://minicache.vmv.re/)，[作者仓库](https://github.com/AkideLiu/MiniCache)。论文覆盖 Llama、Phi-3、Mistral、Mixtral，无训练。固定配对的简化对照可验证共享机制，官方结果须以具有保留策略的版本单列。难度中高 |
| [KIVI / A Tuning-Free Asymmetric 2bit Quantization](https://proceedings.mlr.press/v235/liu24bz.html)，ICML 2024 | K 按通道、V 按 token 分组低比特，保留近期高精度。较早工作，xKV 的 MInference 依赖仍提供 KIVI Triton 路径，适用独立量化基线 | [MIT](https://github.com/jy-yuan/KIVI/tree/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6)，`models/llama_kivi.py`、`quant/`。官方 Llama/Mistral，CUDA，自定义核，无训练。难度中高。均匀打包量化列为控制组 |
| [BellowsKV / One Latent for Many Layers](https://arxiv.org/html/2610.35023v1)，2026 arXiv | 共享隐藏状态 latent、逐层升维，可量化或驱逐；有最新官方代码、真实部署对照与失效边界 | [官方代码](https://github.com/MorrisZJ/BellowsKV/tree/74cefc5b3e0dafc249e3f5ca7477f9726eb0c809)。论文校准原版与 Flash 部署版分开。官方 Flash 范围为 Llama-3.1-8B / Qwen3.5-9B、Hopper、BF16，Turbo 另含蒸馏。难度高，小 Qwen 路径和官方系统均待验证 |

控制组固定为 Full KV、校准独立低秩、固定相邻残差（以重建前层编码）、实际字节匹配量化、随机正交投影。Oracle 前层仅允许离线诊断。所有独立简化对照按自己的名称报告。压缩预算以 BF16 Full KV 物理字节为准，包含 basis 和量化辅助存储。

### 路线 B · 原生模型

| 方法 | 来源与用途 | 执行方式 |
|---|---|---|
| Standard GQA | [GQA，EMNLP 2023](https://aclanthology.org/2023.emnlp-main.298/)，标准模型，KVPath/FusedKV 仍使用 | Level 0 独立实现。质量需训练，系统可从随机权重验证 |
| CLA | [NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/9e23d020c18e4c40d81c6a0fc7a46f68-Abstract-Conference.html)，两层共享 KV，KVPath 与 YOCO++ 仍讨论 | 独立实现 KVPath Table 1 的带局部窗口版本，官方原始实现入口未确认。难度低中，质量需训练 |
| ResGQA / RollGQA | [KVPath v1 §2–3](https://arxiv.org/html/2611.16072v1)，2026 预印本，密集增量与槽位滚动 | [官方代码](https://github.com/luoxuan-cs/KVPath)空；[HF 文件](https://huggingface.co/xuan-luo/KVPath/tree/38a0ed3a0ac3b7a3f9ffdde1c9e400967a83d334)无权重。优先独立 ResGQA，复杂变体依证据与预算决定。质量需匹配预训练 |
| FusedKV / FusedKV-Lite | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/8c22e5e918198702765ecff4b20d0a90-Abstract-Conference.html)，多个前层状态融合 | [Triton 代码](https://github.com/LivingFutureLab/FusedKV/tree/8205410c61ed38107bf3147dc1960cd37d9b8fbf)，需匹配数据和训练预算，难度高，排在最小三组之后 |

## 最近 12 个月 · 2025-12-13 至 2026-12-13

- 原生架构：KVPath v1、正式 ICLR FusedKV、[YOCO++ v1](https://arxiv.org/html/2604.13556v1)（前半生成 KV，底层 KV 以残差增强共享记忆，录用及官方代码暂未核实）。[原 YOCO，NeurIPS 2024](https://proceedings.nips.cc/paper_files/paper/2024/hash/0df38cd13520747e1e64e5b123a78ef8-Abstract-Conference.html) 提供下半自解码、上半跨解码架构参照。原生机制需要独立训练对照。
- 冻结模型：xKV 正式版和 BellowsKV 有实验入口。[DepthWeave-KV v1](https://arxiv.org/html/2607.06523v1) §3 用分组残差因子、token 可变 rank 与误差反馈。尚未找到公开作者实现或正式出版记录。[AlignPred v1](https://arxiv.org/html/2610.17970v1) §3 先局部坐标对齐，再用重建块预测并编码残差。尚未找到官方实现或正式出版记录。两者引用作竞争对象，未将论文指标列入实测。
- 隐藏状态与恢复：[RISK-KV v1](https://arxiv.org/html/2610.29544v1) §III 用双侧精确锚点与 ridge 回归恢复历史层状态，服务迁移的恢复目标独立于逐 token 热路径。[AnchorKV v1](https://arxiv.org/html/2611.00117v1) §4 以残差流锚点及级联 replay 做无损恢复；同名 [EMNLP 2026 AnchorKV](https://aclanthology.org/2026.emnlp-main.2428/) 是语义保留与覆盖驱动的淘汰法。两篇原始论文分别登记，恢复版官方代码与正式录用未证实。
- 早期直接参照：[XQuant/XQuant-CL](https://arxiv.org/html/2508.10395v1) §3 量化层输入并重投影 KV，CL 版本编码跨层输入差分，2025-08 初版超出检索窗。正式录用与作者实现版本待核。
- 新增竞争对象：[Healing Unlocks Deep Cross-Layer KV Cache Compression](https://arxiv.org/abs/2612.15818v1)，2026-12-09 预印本，冻结权重、训练每 16 层共享 latent 的编解码器。作者报告高压缩下的延迟与多文档退化；需确认作者实现、训练预算及模型适配。[LowRAM](https://arxiv.org/abs/2611.07025v1) 结合低秩 K、由 K 预测 V 与难 token 残差；[TurboQuant](https://arxiv.org/abs/2504.19874) 及 [vLLM 的实现入口](https://docs.vllm.ai/en/v0.35.0/api/vllm/model_executor/layers/quantization/turboquant/) 是更新的量化和部署对照候选。
- [CORAL-KV](https://arxiv.org/abs/2610.12514v1) 的校准预测加量化残差针对自回归视频，保留方法学旁证。[KVDiagnosis](https://arxiv.org/abs/2608.09412v1) 提供长上下文压缩错误的诊断参照。近一年检索以第一阶段索引、arXiv 原文、会议 proceedings 和作者仓库交叉核验。
