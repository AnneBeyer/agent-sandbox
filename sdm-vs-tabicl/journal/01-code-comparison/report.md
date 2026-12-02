# NVIDIA `structured-data-models` vs. `soda-inria/tabicl`: code comparison

This report compares two model implementations in
[NVIDIA/structured-data-models](https://github.com/NVIDIA/structured-data-models)
(`sdm`) against the reference TabICLv2 implementation in
[soda-inria/tabicl](https://github.com/soda-inria/tabicl) (`tabicl`):

1. `sdm.models.TabICLv2`, NVIDIA's port of TabICLv2 that loads the original
   checkpoints.
2. `sdm.models.KumoTabular(size="small")`, NVIDIA's own model, which is derived
   from the TabICLv2 design.

Each section sorts the differences into three groups:

- **(a)** performance changes that leave predictions unchanged,
- **(b)** performance or implementation changes that can change predictions,
- **(c)** architectural changes that do change predictions.

## Method and limits

- Commits read: `sdm` at `[`9eb0395`](https://github.com/NVIDIA/structured-data-models/tree/9eb03956c861bf1468a3fe209fa6e49259ab7cbc)` (2026-12-02), `tabicl` at `[`f8bfc76`](https://github.com/soda-inria/tabicl/tree/f8bfc761d736ab2cd4cc20334454a443bdcf2c07)`
  (2026-11-26). All links are permalinks to these commits.
- **Update:** the [parity check](../02-parity-check/report.md) has since run
  both implementations on CPU. It confirms the items it could test and
  corrects 1b item 1 below.
- **This is a static code reading. Neither model was run.** The (a)/(b)
  classification is my reading of the code, not a measured result. "Unchanged"
  in (a) means the same mathematics; bit-identical outputs are not guaranteed,
  because chunk sizes, in-place writes and kernel choice change floating-point
  rounding. The `sdm` repository has no test that compares its TabICLv2 port
  against `tabicl` outputs, so parity is unverified there too.
- No speed-up was measured. Where a saving is quantified, it is derived from
  tensor shapes.
- The preprocessing code (`sdm.processing`) was only read where a model recipe
  uses it.

## Summary

| | TabICLv2 port | Kumo Tabular small |
|---|---|---|
| Weights | Original `jingang/TabICL` checkpoints, remapped | Own checkpoints (`nvidia/Kumo-Tabular`) |
| Network architecture vs. `tabicl` | Identical | Changed in about ten places |
| Largest safe speed-ups | Reserved CLS columns no longer run through column attention; last ICL layer runs on query rows only; in-place buffers; GPU preprocessing | Same infrastructure, plus fused RoPE+RMSNorm+cast kernel and `torch.compile` support |
| Largest sources of prediction drift | GPU preprocessing and different random streams; AMP policy; hierarchical classification without the `1e-6` floor | Not comparable: different model |

The port keeps the TabICLv2 network exactly, so section 1 has an empty (c)
group for the network itself. Kumo Tabular small keeps the three-stage layout
and nearly the same size (27.46M and 28.47M parameters for classifier and regressor, against 27.55M and 28.54M), but
changes the cell embedding, normalization, attention scaling, block order and
many-class handling.

## 1. TabICLv2 port (`sdm/models/tabiclv2`)

Module mapping, as encoded in the checkpoint remapping
[`tabiclv2/ckpt.py:41-134`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/tabiclv2/ckpt.py#L41-L134):

| `tabicl` | `sdm` |
|---|---|
| `ColEmbedding` [`embedding.py:208`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/embedding.py#L208) and `RowInteraction` [`interaction.py:248`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/interaction.py#L248) | `RowEmbedding` [`tabiclv2/row_embedding.py:22-228`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/tabiclv2/row_embedding.py#L22-L228) |
| `ICLearning` [`learning.py:241`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/learning.py#L241) | `ICLBlock` [`tabiclv2/icl.py:22-139`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/tabiclv2/icl.py#L22-L139) |
| `MultiheadAttentionBlock` [`layers.py:289`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/layers.py#L289) | `TabICLv2TransformerBlock` [`tabiclv2/block.py:17-67`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/tabiclv2/block.py#L17-L67) on top of `sdm.nn.TransformerBlock` [`attention.py:495-910`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/nn/attention.py#L495-L910) |
| `InducedSelfAttentionBlock` [`layers.py:528`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/layers.py#L528) | `InducedTransformerBlock` [`set_transformer.py:18-170`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/nn/set_transformer.py#L18-L170) |
| `QASSMaxMLP` [`ssmax.py:120`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/ssmax.py#L120) | `QASSMax` [`scaling.py:53-130`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/nn/scaling.py#L53-L130) |
| `InferenceManager` [`inference.py:598`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/inference.py#L598) | Chunking inside `TransformerBlock.forward` [`attention.py:683-824`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/nn/attention.py#L683-L824) |
| `EnsembleGenerator` and sklearn pipeline [`preprocessing.py:918`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_sklearn/preprocessing.py#L918) | `Recipe` [`tabiclv2/recipe.py:7-46`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/tabiclv2/recipe.py#L7-L46) |

### 1a. Performance only, predictions unchanged

| # | Change | `sdm` | `tabicl` |
|---|---|---|---|
| 1 | **Reserved CLS columns skip column attention.** `tabicl` pads four dummy columns filled with `-100` before the column stage, so that the row stage can overwrite them with CLS tokens. In the target-aware v2 model the label embedding is added to the training rows of those columns, so they no longer match the skip value and run through all three set-attention blocks. `sdm` embeds only the real columns into slots `K:` of a `[R, K+C, D]` buffer and writes the readout tokens into slots `:K` afterwards. The saving is 4 of `C+4` column sequences, about 29% of the column stage at 10 columns and 4% at 100. Columns are independent in this stage, so other columns are unaffected. | [`tabiclv2/row_embedding.py:131-153`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/tabiclv2/row_embedding.py#L131-L153), [`tabiclv2/row_embedding.py:205-213`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/tabiclv2/row_embedding.py#L205-L213) | [`embedding.py:469`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/embedding.py#L469), [`embedding.py:389`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/embedding.py#L389), [`layers.py:673-682`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/layers.py#L673-L682), [`interaction.py:248`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/interaction.py#L248) |
| 2 | **No skip-value bookkeeping.** `SkippableLinear` and the ISAB compare the full activation tensor against `-100` on every call and branch on `.any()`, which forces a GPU sync. `sdm` has no skip value. | [`linear.py:12-46`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/nn/linear.py#L12-L46) | [`layers.py:133-135`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/layers.py#L133-L135), [`layers.py:673-682`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/layers.py#L673-L682) |
| 3 | **Last ICL layer runs on query rows only.** `tabicl` updates training and test rows in all 12 ICL blocks and slices off the training rows after the decoder. `sdm` passes only `x[R_train:]` as queries to the last block. `tabicl` already does the equivalent for the last row block (CLS tokens only), and `sdm` keeps that. | [`tabiclv2/icl.py:114-131`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/tabiclv2/icl.py#L114-L131) | [`learning.py:274`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/learning.py#L274), [`learning.py:329`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/learning.py#L329) |
| 4 | **In-place execution without autograd.** One preallocated buffer holds the cell embeddings and readout tokens; the input projection, every block's residual additions and the block outputs write into it through `out=`. This removes the `torch.cat` with the CLS tokens and one full-size temporary per block. | [`tabiclv2/row_embedding.py:131-153`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/tabiclv2/row_embedding.py#L131-L153), [`attention.py:872-881`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/nn/attention.py#L872-L881), [`linear.py:12-46`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/nn/linear.py#L12-L46) | [`layers.py:471-472`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/layers.py#L471-L472) |
| 5 | **Label encoder as an embedding lookup.** `OneHotAndLinear` builds a one-hot matrix and multiplies it. The port folds weight and bias into an `Embedding` table when the checkpoint is loaded. | [`tabiclv2/ckpt.py:48-56`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/tabiclv2/ckpt.py#L48-L56) | [`layers.py:55-89`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/layers.py#L55-L89) |
| 6 | **Mixed-radix digits batched.** For more than 10 classes, `tabicl` runs the column transformer once per digit in a Python loop. `sdm` stacks the digits as a leading batch dimension and averages afterwards. Peak memory grows by the number of digits. | [`tabiclv2/row_embedding.py:120-153`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/tabiclv2/row_embedding.py#L120-L153), [`tabiclv2/row_embedding.py:198-202`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/tabiclv2/row_embedding.py#L198-L202) | [`embedding.py:406-411`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/embedding.py#L406-L411) |
| 7 | **Hierarchical classification tree built with tensor operations.** `tabicl` maps every label through a Python dict (`node.class_mapping[c.item()] for c in y`) and can move node data to the CPU. `sdm` uses `unique(return_inverse=True)` and boolean masks on the device, and skips the forward pass for nodes with a single class. The class grouping rule gives the same balanced partition. | [`tabiclv2/icl.py:230-304`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/tabiclv2/icl.py#L230-L304), [`tabiclv2/icl.py:393-421`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/tabiclv2/icl.py#L393-L421) | [`learning.py:168-215`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/learning.py#L168-L215), [`learning.py:118-166`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/learning.py#L118-L166) |
| 8 | **Analytic chunk sizing.** `tabicl` estimates peak memory with fitted coefficients, picks a batch size, and retries with smaller batches on out-of-memory errors. `sdm` computes a per-example byte bound (`8 * length * element_size * channels`, 10 for 16-bit) and limits each chunk to 5% of device memory (`SDM_CHUNK_MEMORY_FRACTION`). There is no retry path. Chunks split independent batch elements, so results are the same. | [`tabiclv2/block.py:58-67`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/tabiclv2/block.py#L58-L67), [`attention.py:894-910`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/nn/attention.py#L894-L910), [`_memory.py:48-58`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/_memory.py#L48-L58) | [`inference.py:46`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/inference.py#L46), [`inference.py:1424`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/inference.py#L1424) |
| 9 | **KV cache covers more cases and is offloaded asynchronously.** `tabicl` refuses KV caching for more than 10 classes. `sdm` caches the batched mixed-radix column blocks and one KV set per tree node. With several estimators on a discrete GPU, each estimator's cache is copied to pinned CPU memory after fit and prefetched on a separate CUDA stream during predict. `tabicl` has disk offload and a `"repr"` cache mode that `sdm` lacks. | [`tabiclv2/icl.py:306-357`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/tabiclv2/icl.py#L306-L357), [`base/icl.py:320-391`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/base/icl.py#L320-L391), [`base/model.py:46-58`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/base/model.py#L46-L58) | [`embedding.py:853`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/embedding.py#L853), [`learning.py:804`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/learning.py#L804), [`inference.py:293`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/inference.py#L293) |
| 10 | **Attention shortcuts.** A single key skips attention and returns the value. Batches above 65,535 are split inside a custom operator so that `torch.compile` does not retrace. Empty inputs return early. | [`attention.py:155-185`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/nn/attention.py#L155-L185), [`sdpa.py:14-71`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/_kernels/sdpa.py#L14-L71) | [`attention.py:49-130`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/attention.py#L49-L130) |

Two places where the port does slightly more work than `tabicl`:

- When queries and keys are the same tensor (row blocks) or the keys are a
  slice of the queries (ICL blocks), `tabicl` normalizes once and reuses the
  result [`layers.py:450-454`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/layers.py#L450-L454). `sdm` applies the
  layer norm separately to the query and the key/value input
  [`attention.py:844-861`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/nn/attention.py#L844-L861).
- The default ensemble loop runs one estimator per forward pass
  (`estimator_batch_size=1`) [`base/icl.py:638-651`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/base/icl.py#L638-L651), where
  `tabicl` batches 8 [`classifier.py:292`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_sklearn/classifier.py#L292).

### 1b. Performance or implementation changes that can change predictions

| # | Change | Expected size of effect | `sdm` | `tabicl` |
|---|---|---|---|---|
| 1 | **Preprocessing on the GPU in torch.** `tabicl` runs sklearn and SciPy on NumPy arrays. `sdm` reimplements the same steps as tensor processors: mean imputation, constant-column removal, standardize (`eps=1e-6`), clip to ±100, identity or Yeo-Johnson, log-clip at 4 sigma. The Yeo-Johnson exponent comes from a vectorized golden-section search with 44 fixed steps instead of SciPy's Brent optimizer. Tables default to `float32`. Measured: the drift comes from `float32`; in `float64` the two optimizers agree to 4e-8. | Small numerical differences per feature | [`tabiclv2/recipe.py:7-46`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/tabiclv2/recipe.py#L7-L46), [`power.py:161-236`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/processing/numerical/power.py#L161-L236) | [`preprocessing.py:646`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_sklearn/preprocessing.py#L646), [`preprocessing.py:274`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_sklearn/preprocessing.py#L274) |
| 2 | **Different random streams for the ensemble.** Column permutations (Latin square), class shifts and the identity/power assignment come from a torch generator, not NumPy with `random_state=42`. Ensemble members therefore see different views. | Within ensemble noise, but not reproducible against `tabicl` | [`tabiclv2/recipe.py:22-36`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/tabiclv2/recipe.py#L22-L36) | [`preprocessing.py:784`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_sklearn/preprocessing.py#L784), [`classifier.py:510`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_sklearn/classifier.py#L510) |
| 3 | **Precision policy.** `tabicl` chooses for the user: AMP off for small data (under 1024 rows and under 60 features), AMP on above that, FlashAttention-3 from 10,240 rows, and FA3 casts to `float16` even without AMP. `sdm` runs in whatever autocast context the caller sets and always uses PyTorch SDPA for this model. Its examples and benchmarks use `float16` autocast for every size. Preprocessing and output processing are forced to run outside autocast. | Half-precision noise on small tables where `tabicl` would use `float32` | [`base/icl.py:189-222`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/base/icl.py#L189-L222), [`attention_backend.py:73-123`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/nn/attention_backend.py#L73-L123), [`quickstart.py:21`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/examples/tabular/quickstart.py#L21) | [`base.py:68-144`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_sklearn/base.py#L68-L144), [`attention.py:109-126`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/attention.py#L109-L126) |
| 4 | **RoPE in the autocast dtype.** `tabicl` disables autocast around the rotation. `sdm` casts the sine and cosine tables to the activation dtype and rotates there. | Half-precision rounding in the row blocks under AMP | [`rope.py:93-111`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/nn/rope.py#L93-L111) | [`rope.py:56-57`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/rope.py#L56-L57) |
| 5 | **FP8 KV cache (opt-in).** `fit(..., kv_cache_dtype="fp8_per_head")` stores keys and values as E4M3 with one `float32` scale per head, a quarter of the `float32` size. The default attention backend dequantizes before attention. A Triton kernel that multiplies directly in FP8 exists (`FP8AttentionBackend`) but no model selects it; only tests swap it in. | Lossy by design; off by default | [`cache.py:58-189`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/cache.py#L58-L189), [`attention.py:461-475`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/nn/attention.py#L461-L475), [`attention_backend.py:174-273`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/nn/attention_backend.py#L174-L273) | Not present |
| 6 | **Hierarchical classification in log space.** Not a speed change. `tabicl` multiplies node probabilities and returns `T * log(p + 1e-6)`. `sdm` adds log-probabilities and returns `T * log p` without the floor. Classes with probability near or below `1e-6` get different logits before ensemble averaging. | Affects only tasks with more than 10 classes, mostly the low-probability tail | [`tabiclv2/icl.py:141-207`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/tabiclv2/icl.py#L141-L207), [`tabiclv2/icl.py:359-391`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/tabiclv2/icl.py#L359-L391) | [`learning.py:338-411`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/learning.py#L338-L411), [`learning.py:486`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/learning.py#L486) |
| 7 | **Regression post-processing.** `tabicl` converts the 999 raw quantiles to a distribution object (`QuantileToDistribution`) and averages the requested statistic over estimators. `sdm` sorts the quantiles, averages them over estimators and returns them. | The returned object differs; a mean computed from it can differ slightly | [`tabiclv2/recipe.py:41-45`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/tabiclv2/recipe.py#L41-L45) | [`quantile_dist.py:1478`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/quantile_dist.py#L1478), [`regressor.py:756`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_sklearn/regressor.py#L756) |

### 1c. Architectural changes

None in the network. The port loads `tabicl-classifier-v2-20260212.ckpt` and
`tabicl-regressor-v2-20260212.ckpt` unchanged
[`tabiclv2/model.py:180-201`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/tabiclv2/model.py#L180-L201) and keeps:

- feature grouping with shifts 1, 2, 4 [`tabiclv2/row_embedding.py:114-118`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/tabiclv2/row_embedding.py#L114-L118) (`tabicl`: [`embedding.py:236`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/embedding.py#L236)),
- 3 column blocks with 128 inducing points, 3 row blocks, 12 ICL blocks, 8 heads, width 128 and 512 [`tabiclv2/model.py:258-298`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/tabiclv2/model.py#L258-L298),
- pre-norm LayerNorm shared between query and key/value [`tabiclv2/block.py:30-45`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/tabiclv2/block.py#L30-L45),
- element-wise QASSMax in the inducing block and the ICL blocks only [`tabiclv2/row_embedding.py:49-70`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/tabiclv2/row_embedding.py#L49-L70),
- non-interleaved RoPE with base 100,000 in the row blocks [`tabiclv2/row_embedding.py:77-82`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/tabiclv2/row_embedding.py#L77-L82), which matches the v2 setting ([`CHANGES.md:49`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/CHANGES.md#L49)),
- softmax temperature 0.9 on averaged logits [`tabiclv2/recipe.py:41-45`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/tabiclv2/recipe.py#L41-L45).

`RowEmbedding.forward` accepts `train_mask` and `max_keys` (random subsampling
of context keys in column attention)
[`tabiclv2/row_embedding.py:172-178`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/tabiclv2/row_embedding.py#L172-L178). `TabICLv2` never passes
them; `KumoRelational` does.

## 2. Kumo Tabular small (`sdm/models/kumo/tabular`)

Kumo Tabular is a separately trained model, so every item in 2c changes
predictions relative to TabICLv2, and 2a/2b are relative to how `tabicl`
executes the comparable step.

Configuration [`tabular/model.py:24-64`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/kumo/tabular/model.py#L24-L64) against the
TabICLv2 defaults [`tabicl.py:153-201`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/tabicl.py#L153-L201):

| | TabICLv2 | Kumo small | Kumo medium | Kumo large |
|---|---|---|---|---|
| Cell width | 128 | 128 | 256 | 256 |
| Column and row blocks | 3 + 3, sequential | 4 + 4, interleaved | 6 + 6, interleaved | 6 + 6, interleaved |
| Heads in column and row blocks (head width) | 8 (16) | 4 (32) | 4 (64) | 4 (64) |
| Inducing points | 128 | 128 | 256 | 256 |
| Feature group size | 3 | 3 | 3 | 3 |
| Fourier frequencies per group member | none | 32 | 32 | 32 |
| Readout tokens | 4 | 4 | 4 | 4 |
| Row vector to ICL width | 512, direct | 512, direct | 1024 to 512, linear projection | 1024, direct |
| ICL blocks, heads | 12, 8 | 12, 8 | 24, 8 | 24, 16 |
| KV heads used by query rows in ICL | all | all | 2 | 2 |
| Parameters | 27.55M to 28.54M | 27.46M | not stated per size | up to 215.68M |

### 2a. Performance only, predictions unchanged

Kumo Tabular uses the shared `sdm` infrastructure, so items 3, 4, 8, 9 and 10
of section 1a apply unchanged (query-only last ICL layer
[`tabular/icl.py:92-128`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/kumo/tabular/icl.py#L92-L128), in-place buffer
[`tabular/row_embedding.py:130-156`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/kumo/tabular/row_embedding.py#L130-L156), analytic chunk sizing
[`tabular/block.py:77-85`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/kumo/tabular/block.py#L77-L85), offloaded KV cache). Items
specific to this model:

| # | Change | `sdm` |
|---|---|---|
| 1 | **Readout tokens never enter column attention.** Column blocks run on slots `K:` of the buffer and row blocks on the whole buffer. This is the same saving as 1a item 1, repeated in each of the four stages. | [`tabular/row_embedding.py:170-231`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/kumo/tabular/row_embedding.py#L170-L231) |
| 2 | **Row-chunked cell embedding.** The Fourier features are computed for a bounded number of rows at a time and projected straight into the output buffer, with `sin` and `cos` written into views of one workspace. | [`tabfm/cell_embedding.py:136-188`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/tabfm/cell_embedding.py#L136-L188), [`tabfm/cell_embedding.py:190-250`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/tabfm/cell_embedding.py#L190-L250) |
| 3 | **Imputation means cached at fit.** The per-column context means used for missing values are stored in the cache, so predict does not need the context rows. | [`tabular/cell_embedding.py:51-69`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/kumo/tabular/cell_embedding.py#L51-L69) |
| 4 | **Compiled predict with dynamic row counts.** `compile_predict` marks the row dimension of the query and of the cached tensors as dynamic, so one graph serves any query and context size. Cache copies are compiled as nested regions so each layer's full KV tensors are freed. | [`compile.py:21-86`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/base/compile.py#L21-L86), [`tabular/model.py:179-196`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/kumo/tabular/model.py#L179-L196), [`tabular/icl.py:168-175`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/kumo/tabular/icl.py#L168-L175) |
| 5 | **Memory-based batch size helpers.** `estimate_fit_batch_size` and `estimate_predict_batch_size` compute how many estimators or query rows fit a byte budget. | [`batching.py:15-139`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/kumo/tabular/batching.py#L15-L139) |
| 6 | **Many-class tasks batched.** ECOC sub-tasks run as one leading batch dimension, and the codebook and per-task KV caches are stored for predict. | [`ecoc.py:45-141`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/base/ecoc.py#L45-L141) |
| 7 | **Padded training batches.** `forward_train` takes per-table `num_columns` and `train_size` and masks with key lengths, so tables of different shape train in one batch. The training script can switch attention to FlashAttention-3. Inference is unaffected. | [`tabular/model.py:365-382`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/kumo/tabular/model.py#L365-L382), [`train.py:248-260`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/train/kumo/tabular/train.py#L248-L260) |

### 2b. Performance changes that can change predictions

| # | Change | Expected size of effect | `sdm` |
|---|---|---|---|
| 1 | **Fused RoPE + RMSNorm + cast kernel.** Under CUDA autocast without gradients, `RMSNorm` dispatches to a Triton kernel that rotates, normalizes and casts to the autocast dtype in one pass. Stock autocast runs RMSNorm in `float32`; the kernel docstring states that the rotation rounds in the input dtype. The eager fallback is used on CPU, with gradients, or for unsupported widths, so results can differ between those paths. | Half-precision rounding in every attention layer's query and key | [`rms_norm.py:14-59`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/nn/rms_norm.py#L14-L59), [`rms_norm_cast.py:27-96`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/_kernels/rms_norm_cast.py#L27-L96) |
| 2 | **FP8 KV cache (opt-in).** Same mechanism as 1b item 5. The model's own test attaches `FP8AttentionBackend` to the ICL layers by hand; it is not the default. | Lossy by design; off by default | [`cache.py:179-189`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/cache.py#L179-L189), [`test_model.py:321-334`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/test/models/kumo/tabular/test_model.py#L321-L334) |
| 3 | **Half-precision by convention.** As in 1b item 3, the caller sets autocast, and the examples use `float16` at every size. The batch-size helpers assume `float16`. | Half-precision noise | [`batching.py:15-24`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/kumo/tabular/batching.py#L15-L24) |

### 2c. Architectural changes

| # | Change | Kumo Tabular | TabICLv2 in `tabicl` |
|---|---|---|---|
| 1 | **Fourier cell embedding with type-specific weights.** Each of the 3 grouped values is multiplied by 32 learned frequencies, mapped through `sin` and `cos`, projected with a linear layer and summed over the group. Numerical and categorical columns use separate frequencies and projections, selected by a per-column `categorical_mask`. TabICLv2 uses one `Linear(3, 128)` for all columns. | [`tabfm/cell_embedding.py:45-53`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/tabfm/cell_embedding.py#L45-L53), [`tabfm/cell_embedding.py:101-131`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/tabfm/cell_embedding.py#L101-L131) | [`embedding.py:153`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/embedding.py#L153) |
| 2 | **Feature grouping includes the column itself.** Shifts are `2**i - 1` (0, 1, 3) instead of `2**i` (1, 2, 4). | [`tabfm/cell_embedding.py:74-82`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/tabfm/cell_embedding.py#L74-L82) | [`embedding.py:236`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/embedding.py#L236) |
| 3 | **Native missing values.** NaN cells are replaced by the context mean inside the model, and a bias-free linear layer on the missingness indicators of the group is added to the embedding. TabICLv2 imputes in preprocessing and the model never sees which cells were missing. | [`tabular/cell_embedding.py:32-38`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/kumo/tabular/cell_embedding.py#L32-L38), [`tabular/cell_embedding.py:51-93`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/kumo/tabular/cell_embedding.py#L51-L93) | [`preprocessing.py:58`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_sklearn/preprocessing.py#L58) |
| 4 | **Interleaved column and row blocks.** Four stages of column set-attention followed by row attention, with the readout tokens carried from stage to stage. TabICLv2 runs three column blocks and then three row blocks. | [`tabular/row_embedding.py:69-106`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/kumo/tabular/row_embedding.py#L69-L106), [`tabular/row_embedding.py:173-231`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/kumo/tabular/row_embedding.py#L173-L231) | [`tabicl.py:422-431`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/tabicl.py#L422-L431) |
| 5 | **Fewer, wider heads in the row embedding.** 4 heads of width 32 instead of 8 of width 16. | [`tabular/model.py:25-37`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/kumo/tabular/model.py#L25-L37) | [`tabicl.py:153-201`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/tabicl.py#L153-L201) |
| 6 | **RMSNorm instead of LayerNorm, with separate query and key/value norms.** TabICLv2 shares one LayerNorm (`norm1`) between queries and keys/values. | [`tabular/block.py:55-70`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/kumo/tabular/block.py#L55-L70) | [`layers.py:289`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/layers.py#L289) |
| 7 | **QK-norm.** Projected queries and keys are RMS-normalized per head (no learned scale, `eps=1e-6`) after RoPE, so attention logits depend on direction and the learned scale only. | [`tabular/block.py:15-53`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/kumo/tabular/block.py#L15-L53) | Not present |
| 8 | **Simpler length scaling, also in the row blocks.** `LogScale` multiplies the query by a learned per-head factor times `log n` in the inducing block and the ICL blocks. `GatedLogScale` adds the query-dependent `1 + tanh(MLP(q))` gate in the row blocks. TabICLv2 uses element-wise QASSMax (an MLP of `log n` per head channel, plus the gate) in the inducing and ICL blocks, and no scaling in the row blocks. | [`scaling.py:133-240`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/nn/scaling.py#L133-L240), [`tabular/row_embedding.py:73-104`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/kumo/tabular/row_embedding.py#L73-L104), [`tabular/icl.py:40-51`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/kumo/tabular/icl.py#L40-L51) | [`ssmax.py:120`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/ssmax.py#L120) |
| 9 | **Bias-free target projection for regression.** | [`tabular/row_embedding.py:54`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/kumo/tabular/row_embedding.py#L54), [`tabular/icl.py:38`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/kumo/tabular/icl.py#L38) | [`learning.py:113`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/learning.py#L113) |
| 10 | **ECOC for more than 10 classes.** Random codebooks in which each sub-task separates 9 classes and merges the rest; log-probabilities are averaged over the sub-tasks where a class is separate. TabICLv2 uses mixed-radix label digits in the column stage and a class hierarchy in the ICL stage. | [`ecoc.py:28-199`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/base/ecoc.py#L28-L199), [`tabular/model.py:275-284`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/kumo/tabular/model.py#L275-L284) | [`embedding.py:246`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/embedding.py#L246), [`learning.py:338`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_model/learning.py#L338) |
| 11 | **Different default recipe.** Preprocessing in `float64`; four feature transforms in rotation (identity, Yeo-Johnson, robust scale with saturating clip at ±3, rank-Gaussian) instead of two; random sign flips of features and of the regression target; count features for categoricals with at least 50 categories; at most 500 columns per estimator; no softmax temperature; a 20% trimmed mean over estimators for regression. | [`tabular/recipe.py:9-71`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/kumo/tabular/recipe.py#L9-L71) | [`classifier.py:284-293`](https://github.com/soda-inria/tabicl/blob/f8bfc761d736ab2cd4cc20334454a443bdcf2c07/src/tabicl/_sklearn/classifier.py#L284-L293) |

The ICL stage of the small model otherwise matches TabICLv2: 12 pre-norm
blocks of width 512 with 8 heads, a GELU feed-forward of twice the width, query
rows attending to context rows only, and the same two-layer head
[`tabular/icl.py:17-59`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/kumo/tabular/icl.py#L17-L59).

### What changes between small, medium and large

Medium and large are mostly scaled up (see the configuration table), but two
things are not pure scaling:

1. **Query rows use only 2 key/value heads in the ICL stage (medium and
   large).** With `num_icl_key_value_heads_for_query=2`, each ICL layer runs
   twice: context rows attend to the context with all heads, then query rows
   attend with all query heads grouped onto the first 2 key/value heads
   (grouped-query attention). The KV cache keeps only those 2 heads, so it is
   4 times smaller for medium and 8 times smaller for large. The small model
   sets this to `None` and uses standard attention. This is trained behaviour
   (`forward_train` applies the same split), so it is an architectural
   difference, not only a cache optimization.
   [`tabular/model.py:36`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/kumo/tabular/model.py#L36),
   [`tabular/icl.py:115-120`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/kumo/tabular/icl.py#L115-L120),
   [`tabular/icl.py:130-164`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/kumo/tabular/icl.py#L130-L164)
2. **Medium has a projection between the stages.** Four 256-wide readout
   tokens give a 1024-wide row vector, which a linear layer reduces to the
   512-wide ICL stage. Small (4 x 128 = 512) and large (4 x 256 = 1024) feed
   the concatenated tokens in directly.
   [`tabular/model.py:335-342`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/kumo/tabular/model.py#L335-L342)

The default model is `size="large"` [`tabular/model.py:145`](https://github.com/NVIDIA/structured-data-models/blob/9eb03956c861bf1468a3fe209fa6e49259ab7cbc/sdm/models/kumo/tabular/model.py#L145).

## Open points

- The classification into (a) and (b) should be checked by running both
  implementations on the same preprocessed tensors. Feeding `tabicl`'s
  preprocessed ensemble into `_TabICLv2` directly would separate network
  parity from preprocessing drift.
- 1a item 1 depends on the label embedding making the reserved columns differ
  from the skip value. This follows from the code path but was not confirmed
  with a debugger.
- No timing was done, so the relative weight of the items in 1a is unknown.
