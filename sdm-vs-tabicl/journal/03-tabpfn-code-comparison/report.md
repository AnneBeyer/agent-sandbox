# TabPFN vs. `soda-inria/tabicl`: code comparison

This report applies the structure of the
[first code comparison](../01-code-comparison/report.md) to
[PriorLabs/TabPFN](https://github.com/PriorLabs/TabPFN): how its default model
differs from the reference TabICLv2 implementation in
[soda-inria/tabicl](https://github.com/soda-inria/tabicl), sorted into

- **(a)** execution techniques that do not change what the model computes,
- **(b)** execution choices that can change predictions,
- **(c)** architectural differences.

## Method and limits

- Commits read: TabPFN at [`45e2cdc`](https://github.com/PriorLabs/TabPFN/tree/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33) (2026-12-01, package version 10.3.0),
  `tabicl` at [`f8bfc76`](https://github.com/soda-inria/tabicl/tree/f8bfc761d736ab2cd4cc20334454a443bdcf2c07) (2026-11-26). All links are permalinks.
- The subject is `tabpfn_v3_5.py`, the architecture of TabPFN-3.5, which the
  README names as the default model. Earlier architectures in the repository
  (v2, v2.5, v2.6, v3) and the separate TabPFN-3.5-Fast checkpoint are not
  covered.
- **Static code reading only. TabPFN was not run.** Its weights need a licence
  acceptance and a `TABPFN_TOKEN`, which this session does not have, and I did
  not download them without it.
- **Default preprocessing and ensemble settings of TabPFN-3.5 are not in the
  code.** From v2.5 on, the inference configuration (feature transforms,
  number of estimators, softmax temperature) is stored in the checkpoint
  [`inference_config.py:517-540`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/inference_config.py#L517-L540). Statements about
  preprocessing below describe what the code supports, not what TabPFN-3.5
  uses.
- TabPFN-3.5 is a separately trained model, so there is no shared checkpoint
  and no parity to test, unlike NVIDIA's TabICLv2 port. Groups (a) and (b)
  compare how each code base executes the comparable step.
- Head sizes (`max_num_classes`, `num_buckets`) also come from the checkpoint,
  so parameter counts are estimated from layer shapes.

## Summary

- **TabPFN-3.5 uses the TabICLv2 layout.** It has the same three stages
  (per-column induced set attention, per-row attention with CLS tokens and
  RoPE, row-wise in-context learning), the same feature grouping, the same
  column and row stage sizes, and the same query-aware softmax scaling. The
  TabPFN v3 architecture file in the repository uses induced set attention
  too; v2, v2.5 and v2.6 do not.
- **The architectural differences are concentrated in four places**: the cell
  embedding, normalization, a much larger ICL stage, and the output heads.
- **The largest execution difference is memory handling.** TabPFN never
  materializes the full rows x columns x width tensor: it computes the
  inducing-point states from the training rows once and then pushes rows
  through the column and row stages in chunks. `tabicl` materializes that
  tensor and offloads it to CPU or disk when needed.
- **TabPFN quantizes its key/value cache to int8 by default** when the cache
  is used. `tabicl` keeps it in floating point.
- **TabPFN-3.5 and NVIDIA's Kumo Tabular large made many of the same
  changes to TabICLv2**; see the last section.

## Module mapping

| `tabicl` | TabPFN-3.5 |
|---|---|
| `ColEmbedding` [`embedding.py:208`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/embedding.py#L208) | `FourierPlusMetadataFeatureGroupEmbedder` [`tabpfn_v3_5.py:840`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L840) and `FeatureDistributionEmbedder` [`tabpfn_v3_5.py:1761`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L1761) |
| `InducedSelfAttentionBlock` [`layers.py:528`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/layers.py#L528) | `InducedSelfAttentionBlock` [`tabpfn_v3_5.py:1639`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L1639) |
| `RowInteraction` [`interaction.py:248`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/interaction.py#L248) | `ColumnAggregator` [`tabpfn_v3_5.py:1848`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L1848) |
| `ICLearning` [`learning.py:241`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/learning.py#L241) | `ICLTransformerBlock` [`tabpfn_v3_5.py:1526`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L1526) and `MultiTaskHeads` [`tabpfn_v3_5.py:1983`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L1983) |
| `QASSMaxMLP` [`ssmax.py:120`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/ssmax.py#L120) | `SoftmaxScalingMLP` [`tabpfn_v3_5.py:942`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L942) |
| `InferenceManager` [`inference.py:598`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/inference.py#L598) | `_stages_0_to_2` [`tabpfn_v3_5.py:2769`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L2769), `chunked_evaluate_maybe_inplace` [`chunked_evaluate.py:18`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/shared/chunked_evaluate.py#L18), inference engines [`inference.py:411`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/inference.py#L411) |

## a. Execution techniques that do not change the computation

| # | Technique | TabPFN | `tabicl` |
|---|---|---|---|
| 1 | **Row-chunked column and row stages.** The output of an induced set-attention block for one row depends on the other rows only through the inducing-point states, which are computed from the training rows. TabPFN computes those states first, four columns at a time, and then runs rows through the embedding, the second half of each column block and the whole row stage in chunks of about 1.5 million cells. The rows x columns x width tensor never exists in full. `tabicl` batches over columns in the column stage and over rows in the row stage, so the full tensor exists between the two and is offloaded to pinned CPU memory or disk when it does not fit. | [`tabpfn_v3_5.py:2673`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L2673), [`tabpfn_v3_5.py:2769`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L2769), [`tabpfn_v3_5.py:2965`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L2965), [`tabpfn_v3_5.py:186`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L186) | [`inference.py:1356`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/inference.py#L1356), [`inference.py:293`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/inference.py#L293) |
| 2 | **Last column block skipped for training rows when chunking.** The inducing states of the last block do not need the training rows' output of that block, so it is not computed in the first pass. | [`tabpfn_v3_5.py:2958`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L2958) | Not applicable |
| 3 | **CLS tokens are concatenated after the column stage.** No dummy columns run through column attention. `tabicl` runs four reserved columns through it (measured in the [parity check](../02-parity-check/report.md)). | [`tabpfn_v3_5.py:1916`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L1916) | [`embedding.py:469`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/embedding.py#L469) |
| 4 | **Cache holds inducing states, not projections.** For the column stage, TabPFN caches each block's inducing-point states plus the fitted scaler and rank context. `tabicl` caches the key and value projections of the second attention. For the ICL stage both cache per-layer keys and values. TabPFN also caches the projected decoder keys. | [`tabpfn_v3_5.py:263-296`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L263-L296) | [`layers.py:736`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/layers.py#L736) |
| 5 | **In-place residual updates.** With memory saving on, attention and MLP outputs are added into the input tensor chunk by chunk. A heuristic turns this on above a cell count scaled by free GPU memory, because it is also faster there. | [`chunked_evaluate.py:18-74`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/shared/chunked_evaluate.py#L18-L74), [`memory.py:15-82`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/memory.py#L15-L82) | [`layers.py:471-472`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/layers.py#L471-L472) |
| 6 | **Out-of-memory handling by halving.** Row and column chunk sizes are halved and the stage retried. `tabicl` estimates batch sizes from fitted memory coefficients and also retries. | [`tabpfn_v3_5.py:2910`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L2910) | [`inference.py:46`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/inference.py#L46), [`inference.py:1424`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/inference.py#L1424) |
| 7 | **Hardened attention call.** Batches above the CUDA grid limit of 65,536 are split, the FlashAttention backward index limit is respected, and a math fallback is kept for GPUs without a fast kernel. Grouped-query attention uses the native path where supported and repeats keys otherwise. | [`scaled_dot_product_attention.py:155-241`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/shared/scaled_dot_product_attention.py#L155-L241) | [`attention.py:49-130`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/attention.py#L49-L130) |
| 8 | **Pluggable attention backends.** A registry picks a kernel per call from its shapes: FlashAttention-3, FlashAttention-4 and an MLX backend ship in the tree. `tabicl` has a FlashAttention-3 switch only. | [`attention_backends.py:78-134`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/shared/attention_backends.py#L78-L134), [`fa3_backend.py:108`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/shared/fa3_backend.py#L108), [`fa4_backend.py:290`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/shared/fa4_backend.py#L290) | [`attention.py:109-126`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/attention.py#L109-L126) |
| 9 | **Optional `torch.compile` of block regions** with all leading dimensions marked dynamic. `tabicl` has no compile support. | [`compile_utils.py:30`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/shared/compile_utils.py#L30) | Not present |
| 10 | **Estimators batched by a budget and spread over devices.** One forward pass carries as many ensemble members as fit a budget of 32,768 rows and 768 million cells, and members are dispatched across GPUs. `tabicl` uses a fixed batch of 8. | [`interface.py:178-195`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/interface.py#L178-L195), [`inference.py:1171`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/inference.py#L1171) | [`classifier.py:292`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_sklearn/classifier.py#L292) |
| 11 | **Row-chunked Fourier expansion** in the cell embedder (2048 rows at a time). | [`tabpfn_v3_5.py:892-913`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L892-L913) | Not applicable |

Where TabPFN does not go further than `tabicl`: the ICL stage updates training
and test rows in every layer and slices the test rows afterwards
[`tabpfn_v3_5.py:2396-2430`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L2396-L2430). Classification
needs the final training-row embeddings as decoder keys, so only regression
could skip them in the last layer. Both code bases restrict the last row block
to the CLS tokens [`tabpfn_v3_5.py:1951`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L1951).

## b. Execution choices that can change predictions

| # | Choice | Expected effect | TabPFN | `tabicl` |
|---|---|---|---|---|
| 1 | **Mixed precision whenever the device supports it.** `inference_precision="auto"` turns on `float16` autocast on GPUs at any table size, and `bfloat16` on CPUs with native support. `tabicl` keeps `float32` for small tables. | Half-precision noise on small tables | [`base.py:331-372`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/base.py#L331-L372), [`utils.py:268`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/utils.py#L268) | [`base.py:68-144`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_sklearn/base.py#L68-L144) |
| 2 | **Precision-sensitive steps are kept in `float32`.** RMSNorm widens `float16` inputs, RoPE rotates in `float32`, the Fourier phases are computed in at least `float32`, and the metadata projection runs outside autocast. `tabicl` protects RoPE only. | Reduces the noise from item 1 | [`tabpfn_v3_5.py:560-583`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L560-L583), [`tabpfn_v3_5.py:485-524`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L485-L524), [`tabpfn_v3_5.py:831-837`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L831-L837), [`tabpfn_v3_5.py:935`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L935) | [`rope.py:56-57`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/rope.py#L56-L57) |
| 3 | **int8 key/value cache by default.** With `fit_mode="fit_with_cache"`, the ICL keys and values are stored as int8 with one scale per tensor or batch element unless another precision is requested. `"fp8"`, `"adaptive"` and `"auto"` (unquantized) are the alternatives. The scales are folded into the query and the output, so no dequantized copy is made. The default `fit_mode` does not build a cache. | Lossy; size of the effect not measured | [`inference.py:1138-1168`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/inference.py#L1138-L1168), [`kv_cache.py:51-84`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/kv_cache.py#L51-L84), [`scaled_dot_product_attention.py:78-108`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/shared/scaled_dot_product_attention.py#L78-L108) | [`kv_cache.py:20`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/kv_cache.py#L20) |
| 4 | **Bucketed rank feature.** The per-cell rank is computed against at most 8192 bucket edges per column, so the cache does not grow with the table. Columns with more distinct values get interpolated ranks. | Approximation on tall tables only | [`tabpfn_v3_5.py:168`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L168), [`tabpfn_v3_5.py:3095`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L3095) | Not applicable |
| 5 | **Kernel selection by shape.** FlashAttention-3 takes calls with at least 10,000 rows on eligible GPUs. `tabicl` uses the same threshold of about 10,000 rows but decides once per fit. | Kernel-level rounding | [`fa3_backend.py:123-136`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/shared/fa3_backend.py#L123-L136) | [`base.py:68-144`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_sklearn/base.py#L68-L144) |
| 6 | **Optional GPU preprocessing in `float32`.** Off by default. The docstring states that columns whose spread is small against their magnitude keep fewer distinct values than on the `float64` CPU path. | Only if enabled | [`inference_config.py:306-320`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/inference_config.py#L306-L320) | Not present |
| 7 | **`bfloat16` weights for the ICL stage.** `enable_icl_bf16` converts the ICL blocks; nothing in the package calls it. | Only if called | [`tabpfn_v3_5.py:2236-2242`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L2236-L2242) | Not present |

## c. Architectural differences

Configuration of TabPFN-3.5
[`tabpfn_v3_5.py:86-209`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L86-L209) against TabICLv2
[`tabicl.py:153-201`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/tabicl.py#L153-L201):

| | TabICLv2 | TabPFN-3.5 |
|---|---|---|
| Cell width | 128 | 128 |
| Column blocks, heads, inducing points | 3, 8, 128 | 3, 8, 128 |
| Row blocks, heads | 3, 8 | 3, 8 |
| Feature group size and shifts | 3; shifts 1, 2, 4 | 3; shifts 1, 2, 4 |
| RoPE in row blocks | non-interleaved, base 100,000 | non-interleaved, base 100,000 |
| CLS tokens | 4 | 8 |
| ICL width | 512 | 1024 |
| ICL blocks, heads | 12, 8 | 24, 16 |
| KV heads used by test rows in ICL | all | 1 |
| Feed-forward factor | 2 | 2 |
| Checkpoints | one per task | one for both tasks |
| Parameters | 27.55M (classifier), 28.54M (regressor), measured | roughly 200M, estimated from the 24 ICL blocks of width 1024 |

| # | Difference | TabPFN-3.5 | TabICLv2 in `tabicl` |
|---|---|---|---|
| 1 | **Cell embedding.** Each grouped value is expanded with 32 learned Fourier frequencies, summed over the group and projected. A second projection takes the raw grouped values, their missing-value indicators and Fourier features of each cell's rank within its column. The sum goes through a LayerNorm. TabICLv2 uses one `Linear(3, 128)`. | [`tabpfn_v3_5.py:802-837`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L802-L837), [`tabpfn_v3_5.py:840-940`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L840-L940) | [`embedding.py:153`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/embedding.py#L153) |
| 2 | **Preprocessing inside the model.** The forward pass imputes non-finite cells with the training mean, standardizes with training statistics, encodes NaN, +inf and -inf as indicator values, and computes the in-context rank of every cell. In `tabicl` imputation and scaling happen in the sklearn pipeline and the network never sees which cells were missing. | [`tabpfn_v3_5.py:2572-2624`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L2572-L2624), [`tabpfn_v3_5.py:3283`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L3283), [`tabpfn_v3_5.py:3218`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L3218) | [`preprocessing.py:646`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_sklearn/preprocessing.py#L646) |
| 3 | **RMSNorm with separate query and key/value norms.** TabICLv2 shares one LayerNorm between queries and keys/values. | [`tabpfn_v3_5.py:2111`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L2111), [`tabpfn_v3_5.py:1398-1400`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L1398-L1400) | [`layers.py:289`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/layers.py#L289) |
| 4 | **QK-norm.** Projected queries and keys are RMS-normalized per head, after RoPE in the row blocks. | [`tabpfn_v3_5.py:1096-1110`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L1096-L1110) | Not present |
| 5 | **No biases** in attention projections and feed-forward layers. | [`tabpfn_v3_5.py:1080`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L1080), [`tabpfn_v3_5.py:782-799`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L782-L799) | [`layers.py:185`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/layers.py#L185) |
| 6 | **Twice as many CLS tokens and a four times larger ICL stage.** 8 tokens give a 1024-wide row vector; the ICL stage has 24 blocks and 16 heads. | [`tabpfn_v3_5.py:120-130`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L120-L130) | [`tabicl.py:178-182`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/tabicl.py#L178-L182) |
| 7 | **Test rows attend through one key/value head.** Training rows use all 16 heads; test rows share the first key/value head across their 16 query heads. The cache stores only that head, so it is 16 times smaller. | [`tabpfn_v3_5.py:137`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L137), [`tabpfn_v3_5.py:1310-1331`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L1310-L1331), [`tabpfn_v3_5.py:1346-1353`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L1346-L1353) | Not present |
| 8 | **Target encoders with LayerNorm.** Orthogonally initialized class embeddings or a linear layer, each followed by a LayerNorm, in the column stage and the ICL stage. | [`tabpfn_v3_5.py:749`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L749), [`tabpfn_v3_5.py:2136`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L2136), [`tabpfn_v3_5.py:2176`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L2176) | [`learning.py:111`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/learning.py#L111) |
| 9 | **Retrieval head for classification.** Test rows attend to training rows with one-hot labels as values (6 heads of width 64); the head-averaged attention mass per class is the probability, floored and logged. Any class count up to the checkpoint's maximum is handled in one pass by attending in groups of 64 classes. TabICLv2 uses an MLP to 10 logits, plus mixed-radix label digits and a class hierarchy above 10 classes. | [`tabpfn_v3_5.py:593-746`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L593-L746) | [`learning.py:115`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/learning.py#L115), [`learning.py:338`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/learning.py#L338) |
| 10 | **Bucketed regression head.** A linear layer outputs logits over buckets with fixed spline-shaped borders. TabICLv2 predicts 999 quantiles. | [`tabpfn_v3_5.py:2045-2060`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L2045-L2060), [`tabpfn_v3_5.py:3306`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L3306) | [`tabicl.py:156`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/tabicl.py#L156) |
| 11 | **One multitask model.** The task is an argument of `forward`; both heads share the trunk, each behind its own residual MLP. | [`tabpfn_v3_5.py:1959-2081`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L1959-L2081) | [`learning.py:111-115`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/learning.py#L111-L115) |

Unchanged from TabICLv2: induced set attention with the scaling MLP in the
first attention only [`tabpfn_v3_5.py:1639-1710`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L1639-L1710),
query-aware softmax scaling with the same base and gate MLPs in the ICL
blocks [`tabpfn_v3_5.py:942-1002`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/architectures/tabpfn_v3_5.py#L942-L1002), and target
embeddings added to training rows in both the column and the ICL stage.

The ensemble code supports more than `tabicl`'s two transforms and Latin-square
shuffles, for example a fingerprint feature, feature and sample subsampling,
and outlier removal [`inference_config.py:209-450`](https://github.com/PriorLabs/TabPFN/blob/45e2cdc783a0f9ba43e9f8b493999c8f3a7ddc33/src/tabpfn/inference_config.py#L209-L450). Which of
these TabPFN-3.5 uses is set in its checkpoint and was not read.

## Relation to NVIDIA Kumo Tabular

TabPFN-3.5 and Kumo Tabular large (see the
[first report](../01-code-comparison/report.md)) both start from TabICLv2 and
change it in similar ways.

| | TabPFN-3.5 | Kumo Tabular large |
|---|---|---|
| Fourier cell embedding with 32 frequencies | yes | yes, with separate weights for categorical columns |
| Missing values seen by the model | indicators in the embedding | indicators in the embedding |
| Per-cell rank feature | yes | no (rank-Gaussian is one preprocessing option) |
| RMSNorm and QK-norm | yes | yes |
| ICL stage | 24 blocks, width 1024, 16 heads | 24 blocks, width 1024, 16 heads |
| KV heads for test rows | 1 | 2 |
| Row vector | 8 tokens of width 128 | 4 tokens of width 256 |
| Column and row stage | 3 + 3 blocks, sequential, width 128 | 6 + 6 blocks, interleaved, width 256 |
| Softmax scaling | TabICLv2's MLP form | per-head `log n` factor |
| More than 10 classes | retrieval head | error-correcting output codes |
| Regression output | bucket logits | 999 quantiles |
| KV cache quantization | int8 by default when cached, FP8 optional | FP8 optional |

## Open points

- Running TabPFN-3.5 needs your licence acceptance and a `TABPFN_TOKEN`. With
  it, the model could be added to the numerical comparison of iteration 02,
  and its checkpoint would give the default preprocessing, the head sizes and
  the exact parameter count.
- The effect of the int8 cache and of always-on mixed precision is not
  measured.
