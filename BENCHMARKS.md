# Phase 2 Benchmark

## 模型、数据与任务

| 路线 | 模型 | 配置 |
|---|---|---|
| A | Qwen2.5-0.5B Base | 24 层，14 Q / 2 KV heads，head dimension 64，配置上限 32,768 |
| A | Qwen2.5-1.5B Base | 28 层，12 Q / 2 KV heads，head dimension 128，checkpoint config 上限 131,072；模型卡默认 32,768，当前验证配置不超过 2,048 |
| B | 原生 GQA / CLA / ResGQA | 6 层，hidden 128，4 Q / 2 KV heads，head dimension 32，delta 8，本文实现最近窗口 32，byte vocabulary 256 |

两个冻结模型的 checkpoint 原生 BF16、Apache-2.0、全局 GQA、RoPE theta 1e6，sliding window 禁用。revision 与 WikiText-2 Raw 的三份 Parquet SHA-256 见 `configs/resources.json`。本机在独立 Python 3.12 环境使用 Torch 2.8.0/Transformers 4.55.4。所有模型加载使用本地文件并关闭远程自定义代码。

- WikiText-2：官方 train/validation/test 划分，按一级标题恢复原始文档。SHA-256 逐文档去重并固定 seed 打散。保留文章标题，正文中不同文档边界不拼接到同一评价请求。以 train 文章拟合，验证和测试原始文档独立。冻住模型始终共用 tokenizer 与相同文档，按文档长度筛选到固定预算。
- 自然语言 continuation：冻结模型设置压缩历史前缀 T，评分为后续 64 个 token。第一续写 token 在精确预填充后获得，因此该 token 排除于 NLL 配对比较。逐样本保存 NLL sum、token 数、logits KL、Top-1 和字节。PPL 从 token 加权 NLL 取 exp。与作者多数据集 PPL 平均值不能互换。
- RULER：锁定官方代码提交，`niah_single_1`、官方 base prompt 和 answer prefix，使用固定 seed 与贪心生成。记录 substring match 与严格 EM，前者保留官方这一任务的匹配语义。所测配置是诊断小样本，Full KV 得分低时不作为压缩质量主证据。原始 benchmark 有更多任务与输出长度要求。
- WikiText-2 Byte LM：训练样本只来自官方 train，单 run 488 个完整 batch，总 999,424 byte tokens；相同 seed 内，GQA/CLA/Res 三组使用相同文档流、AdamW、LR、batch 和上下文。每个 seed 各取独立 validation/test 的 16 篇文档、每篇 511 个评分 byte。记录每个 seed 的文档清单。固定 FFN 与总参数近似匹配分开，匹配 FFN 宽度取整数，参数残差单列。
- 无法验证 Qwen 原始预训练对公开 benchmark 的污染。Phase 2 自身从分离的 split 拟合。xKV 式 SVD 每条请求仅使用可见的精确 prefix，评分 token 不参与拟合，区别于冻结的校准 basis。

## 冻结缓存协议

Transformers stock SDPA 完成精确 prefill。压缩历史 prefix 后释放请求持有的原始编码输入，在每层重建历史并与未压缩的新 token 拼接。质量实验为复用同一 prefill 的离线配对评估，运行过程中外部保存精确输入供各方法复用。系统测试在 decode 前释放该外部引用。无损全 KV 路径与 stock cache 对比。相邻 residual 按真实重建父层编码和解码，一个 transient 父层缓冲跨相邻 attention 调用，最后一层清空。随机投影与独立 PCA 共享数据和 rank 预算。xKV 式实现分组宽 2，联合 SVD 用 post-RoPE K/V、精确 SVD、dense reconstruction，无 SR、低比特、在线重拟合或 CUDA 融合核。打包量化按每个 token/head 末维分组，使用 FP16 scale 和 minimum offset，明确记录量化辅助字节。

目标为实际缓存占 BF16 Full KV 的 0.50、0.33、0.25。通过整数 rank 和打包位宽选择最接近的下档，明示实际比例和离散间距。basis、right factor、量化存储、局部窗口和精确尾部均计入持久张量；共享储存按底层 storage 去重。模型级 basis 的字节当前全额归一条请求。控制组的 rank/bit 是按字节公式确定，所有档位均固定，不用测试集挑参数。模型权重、GPU allocator、临时 dense buffers 单列。制表保留实际比例，预算间距超出预定规则时不得声称严格等字节胜出。

## 正确性和性能

计划门槛与单元测试固化在代码中。Qwen FP32 完整序列 vs cached forward 使用 max absolute 与 relative L2 ≤2e-5，BF16 分别 ≤0.02 与 ≤0.012，包含 batch=2、左 padding、显式偏移 RoPE、GQA、滑窗掩码边界。PrefixReplay Full 用相同 prefill 比较 continuation，容差 5e-5 max absolute、1e-5 relative L2。原生 FP32 引用无缓存完整序列，4 种 chunk size，容差相同。量化检查 packed 物理字节和参考反量化，低秩测试满秩、重建父层与共享存储去重。真实 decode 尾部保持原精度。

CPU/MPS timing 与服务器 CUDA timing 分开。随机权重原生计时展示同 checkpoint materialized / compact。独立 frozen profiler 比较相同 SDPA 后端 stock、Full replay、packed quant、xKV 式 prefix，使用恒定输出 token 数、预热和重复原始样本。TTFT 单列首 token 执行，TPOT 在之后的固定输出长度上计算，offline 编码计入 E2E 且独立报告。CUDA 路径同步 wall-clock 并提供 allocator 峰值。MPS 允许已知 SVD/Eigh CPU 回退时，记录为混合后端。CPU、MPS 或 CUDA 单进程的缓存字节应按相同定义分别保存。正式 CUDA 延迟、kernel launch/带宽、最大并发、OOM 边界需实际服务器环境。

## 执行命令

从项目根运行。模型、数据与第三方仓库按 `configs/resources.json` 固定，使用自己的本地路径。

```bash
python -m pip install -r requirements.txt
OMP_NUM_THREADS=2 python -m unittest discover -s tests -v
python -m scripts.native --mode verify --system-context 512 \
  --out results/phase2/raw/native_random_512.json
python -m scripts.native --mode train --data "$DATA_DIR" --train-tokens 1000000 \
  --match-params --out results/phase2/raw/native_level0_matched_params.json
python -m scripts.frozen --model "$MODEL_DIR" --model-id Qwen/Qwen2.5-0.5B \
  --revision 060db6499f32faf8b98477b0a26969ef7d8b9987 --data "$DATA_DIR" \
  --context 512 --fit 16 --samples 12 --split validation \
  --out results/phase2/raw/qwen05_validation_512.json
bash scripts/prepare_ruler.sh "$MODEL_DIR" "$RULER_DIR" 512 16
python -m scripts.performance --model "$MODEL_DIR" \
  --revision 060db6499f32faf8b98477b0a26969ef7d8b9987 --prefix 512 --output 32 \
  --out results/phase2/raw/qwen05_system_512.json
```

常用接口为 `PrefixCodec.decode`、`PrefixReplayCache.update`、`cache.bytes`、`src.evaluation.metrics` 下的公共评价函数，以及 `src.profiling.timing`。可在同一文档清单下接入新的已有方法或单独环境中运行官方基线，使用相同结果字段与预算。MPS 可用时在进程环境设 `PYTORCH_ENABLE_MPS_FALLBACK=1` 并传 `--device mps`，CUDA 则传实际设备和经验证的后端。

## Additional diagnostic entry points

`python -m scripts.native_numeric_audit --out results/phase2/raw/native_numeric_audit.json` compares full-sequence/chunk arithmetic and same-chunk compact/materialized cache behavior for existing Level 0 GQA, CLA, and ResGQA checkpoints. It preserves the registered numeric thresholds.

`scripts.frozen_tasks` evaluates untruncated LongBench v1 `trec` and `multifieldqa_en` subsets through the existing cache adapters. Supply `--model`, `--model-id`, `--revision`, `--data`, `--prompts`, `--calibration`, and `--out`. Fixed seed 6202, 16 distinct contexts per task, maximum 8192 input tokens, greedy generation up to 64 tokens, no chat wrapper for Base checkpoints. Data revision is `THUDM/LongBench@5e628be450b7e67fb7ae6e201bd6d8f7056f7672`; prompts and metric semantics follow `THUDM/LongBench@2e00731f8d0bff23dc4325161044d0ed8af94c1e`. Download source datasets separately and check their usage terms; source text is not redistributed here. These subset scores are distinct from official full-set leaderboard results.

The performance loop releases its local codec reference after attaching the request cache, preventing a previous request from remaining alive during the next prefill. Keep prior benchmark files and use new output names when rerunning.
