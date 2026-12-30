# BF16 runtime and shallow-tree results

[Protocol, commands and scope](../../RUNTIME.md) · [Previous eight-seed quality study](../README.md)

## Single sequence with 2,048 prompt tokens

| Model | Prior FP32 PPL | Prefill ms | Decode ms/step | KV MiB | Peak MiB |
|---|---:|---:|---:|---:|---:|
|Tree K12/V4|120.54|8.272|7.998|3.570|77.810|
|Chain K12/V4|119.96|8.261|7.926|3.570|75.974|
|Chain K8/V4|120.44|8.247|7.911|3.023|75.331|
|Chain K8/V8|120.90|8.285|7.966|3.570|75.970|
|GQA-2|127.96|5.721|5.313|4.000|71.958|
|MQA|129.65|5.559|5.343|2.000|69.645|
|CLA-2 W32|124.96|6.157|5.816|5.076|75.848|

On one A100 40 GB, the compact Tree K12/V4 retained 10.75% less KV memory than GQA-2 and had 5.79% lower perplexity in the previous study. Here its prefill took 44.6% longer, each decode step took 50.5% longer and peak allocation was 8.1% higher. The previous quality scores apply to a 512-token training and scoring context. The 2,048-token row measures system costs only.

The materialized version of the same tree retained 10.132 MiB and peaked at 81.29 MiB. Compact inference still concatenates and reconstructs historical tensors. The table uses synchronized wall time, prefill with a last-position head, 32 fixed decode steps and peak PyTorch allocated memory including parameters. Each main entry takes the median of 18 trials across two checkpoints. This small-model implementation is sensitive to host and launch overhead. No serving-system or production-kernel claim follows.

## Numerical checks

All 784 comparisons within the new BF16 implementation had zero maximum absolute logit difference, including the 504 original comparisons and 280 extended checks. Previously 112/168 compact versus full, 112/168 materialized versus full and 1/168 compact versus materialized exceeded limits. The flagged legacy same-chunk discrepancy was reproduced. The fix applies to BF16Runtime and the new decoding command. The legacy forward remains available for comparison.

Against FP32 on a validation subset, new BF16 perplexity increased by 0.041% on average across seven models. Argmax changed at 4,983 of 387,177 model positions compared with 5,611 for legacy BF16. Agreement across chunk sizes cannot guarantee the same generated text as FP32.

## Exploratory 20M screen

The symmetric rank-8 shallow tree had PPL 259.68 versus 265.06 for Chain and 259.20 for the binary tree. It beat Chain on all three seeds with a mean change of −2.03%. The paired 95% t interval on the loss gap was [−0.04256, +0.00157]. Replication A had a change of −2.11%. The shallow tree beat the binary tree once in three trials. This does not establish an improvement over the binary tree or a benefit at the longer training budget.

[Performance by length and batch](performance.csv) · [Consistency](consistency.csv) · [Precision drift](precision.csv) · [Topology](topology.csv)
