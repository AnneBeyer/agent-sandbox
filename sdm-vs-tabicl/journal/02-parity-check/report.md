# Parity check: `sdm.models.TabICLv2` against `tabicl`

This iteration runs both implementations to test the classification made in
the [code comparison](../01-code-comparison/report.md). It checks which
differences leave predictions unchanged (group a) and which change them
(group b).

## Result

- **The network port is exact.** On identical preprocessed inputs, the `sdm`
  port and `tabicl` agree to `float32` rounding: logits differ by at most
  8.1e-5 on a scale of 12. The group (a) items that could be tested on CPU are
  confirmed.
- **The group (b) items change predictions as predicted, and by small
  amounts.** End-to-end differences between the two default pipelines are the
  same size as the difference between two `tabicl` runs with different seeds.
- **One statement in the code comparison was wrong and is corrected.** The
  Yeo-Johnson drift comes from `float32` arithmetic, not from the different
  optimizer.
- **Everything that needs CUDA is still untested**: mixed precision, RoPE in
  half precision, the fused RMSNorm kernel, FlashAttention-3, memory-based
  chunking, pinned-memory cache offload and `torch.compile`. This session has
  no GPU and cannot reach the GPU hosts.

## Setup

| | |
|---|---|
| Command | `pixi run parity` in `sdm-vs-tabicl/` ([`parity.py`](../../parity.py)) |
| Hardware | 4 CPU cores (x86_64), 15 GB RAM, no GPU |
| Precision | `float32`, no autocast, FlashAttention-3 off |
| Versions | Python 3.12.16, torch 2.9.1+cpu, numpy 2.5.5, scipy 1.18.1, scikit-learn 1.9.1, pandas 3.1.2 |
| Code | `sdm` at `9eb0395`, `tabicl` at `f8bfc76` |
| Run time and memory | 3 min 47 s, 4.1 GB peak |
| Raw numbers | [`results.json`](results.json) |

Datasets, each with a 70/30 split (`random_state=0`):

| Dataset | Rows | Columns | Target |
|---|---|---|---|
| breast_cancer | 569 | 30 | 2 classes |
| digits (first 800 rows) | 800 | 64 (59 non-constant) | 10 classes |
| synthetic (`make_classification`) | 1000 | 20 | 25 classes |
| diabetes | 442 | 10 | regression |

The first attempt used all 1797 digits rows and 1500 synthetic rows and was
killed for lack of memory, because the autograd path keeps every activation.
The sizes above and a single ensemble member on the autograd path fixed that.

## 1. Network parity on identical inputs

`tabicl` preprocessed each dataset into its 8 ensemble members (4 with the
power transform, 4 without). The same tensors went into the `tabicl` network
and into `sdm`'s `_TabICLv2`. This isolates the network from preprocessing and
random streams.

| Dataset | Max abs. logit difference | Mean abs. difference | Largest logit | Same predicted class |
|---|---|---|---|---|
| breast_cancer | 7.1e-5 | 1.0e-5 | 12.4 | 100% |
| digits | 8.1e-5 | 4.6e-6 | 12.3 | 100% |
| diabetes (999 quantiles) | 9.5e-6 | 1.3e-6 | 3.6 | n/a |
| synthetic, 25 classes (logits) | 2.9 | 6.5e-3 | 12.4 | 100% |
| synthetic, 25 classes (probabilities, floor removed) | 1.0e-5 | 1.8e-7 | 0.99 | 100% |

What this confirms from the code comparison:

| Item | Claim | Outcome |
|---|---|---|
| 1a-1 | `tabicl` runs the 4 reserved CLS columns through column attention; `sdm` does not, with no effect on the output | Confirmed. A hook on `tabicl`'s first column block saw `C+4` sequences per table (34 for 30 columns, 63 for 59, 24 for 20, 14 for 10), and outputs match. |
| 1a-3 | Query-only last ICL layer | Confirmed by the matching outputs |
| 1a-4 | In-place execution without autograd | Confirmed. The in-place path and the autograd path of `sdm` give bit-identical outputs (difference 0.0 on all four datasets). |
| 1a-5 | Label encoder folded into an embedding | Confirmed by the matching outputs |
| 1a-6, 1a-7 | Batched mixed-radix digits and tensor-built class hierarchy | Confirmed. With 25 classes the probabilities match to 1e-5 once `tabicl`'s floor is subtracted. |
| 1a-9 | KV cache, including more than 10 classes | Confirmed within `sdm`: `fit` + `predict` equals the one-shot forward pass exactly on three datasets and to 2.4e-7 with 25 classes. `tabicl` cannot cache that case, so there is no cross-check. |
| 1b-6 | Hierarchical classification without the `1e-6` floor changes logits | Confirmed. Raw logits differ by up to 2.9 for classes with near-zero probability. Probabilities differ by about 1e-6 on average, which is the floor. No predicted class changed. |
| (c) | Architecture identical | Confirmed. The remapped checkpoints load and reproduce `tabicl`. Parameter counts are 27,551,618 (classifier) and 28,544,991 (regressor). |

Not tested here: 1a-8 (chunk sizing) and the pinned-memory offload in 1a-9
only activate on CUDA. 1a-2 and 1a-10 are covered only indirectly by the
matching outputs.

## 2. End to end with both default pipelines

Each side ran its own preprocessing and ensemble with 8 estimators. The last
column gives the difference between two `tabicl` runs with `random_state` 42
and 7 as a noise reference.

| Dataset | Mean abs. difference `sdm` vs `tabicl` | Max | Mean abs. difference `tabicl` seed 42 vs 7 | Max |
|---|---|---|---|---|
| breast_cancer (probability) | 2.8e-3 | 5.6e-2 | 3.8e-3 | 1.0e-1 |
| digits (probability) | 8.3e-5 | 2.2e-2 | 1.6e-4 | 2.7e-2 |
| synthetic, 25 classes (probability) | 6.0e-3 | 2.1e-1 | 6.1e-3 | 2.3e-1 |
| diabetes (predicted mean, target range 25 to 346) | 1.10 | 4.02 | 1.14 | 3.86 |

| Dataset | `tabicl` | `sdm` TabICLv2 | Same predicted class |
|---|---|---|---|
| breast_cancer accuracy | 0.9825 | 0.9825 | 100% |
| digits accuracy | 0.9917 | 0.9917 | 100% |
| synthetic 25-class accuracy | 0.623 | 0.643 | 90.7% |
| diabetes RMSE | 55.48 | 55.55 | n/a |

This confirms 1b-1 and 1b-2: the pipelines do not reproduce each other, and
the gap is the size of ordinary ensemble noise. The test sets are small (171,
240, 300 and 133 rows), so the accuracy differences are not significant.

## 3. Preprocessing drift: Yeo-Johnson

`sdm`'s `PowerTransform` and sklearn's `PowerTransformer` were fitted on the
same standardized breast_cancer training data.

| `sdm` input dtype | Max abs. difference in fitted exponent | Max abs. difference in output |
|---|---|---|
| `float32` (default for tables) | 6.8e-4 | 1.6e-3 |
| `float64` | 4.1e-8 | 1.2e-7 |

**Correction to the code comparison (1b-1).** I attributed the drift to the
golden-section search replacing SciPy's Brent optimizer. In `float64` the two
agree to 4e-8, so the optimizer is not the cause. The drift comes from running
the TabICLv2 recipe in `float32`. The Kumo Tabular recipe casts to `float64`
first and would not show it.

## 4. FP8 key/value cache

`fit(..., kv_cache_dtype="fp8_per_head")` runs on CPU with the default
attention backend, which dequantizes before attention. Compared with the
unquantized forward pass of the same model:

| Dataset | Mean abs. difference | Max | Same predicted class |
|---|---|---|---|
| breast_cancer (probability) | 4.6e-4 | 8.0e-3 | 100% |
| digits (probability) | 8.6e-6 | 1.7e-3 | 100% |
| synthetic, 25 classes (probability) | 3.5e-4 | 1.2e-2 | 99.7% |
| diabetes (quantiles, target range 25 to 346) | 0.26 | 1.63 | n/a |

This confirms 1b-5: the FP8 cache is lossy, and the loss is smaller than the
ensemble noise in section 2. The Triton FP8 attention kernel was not tested.

## 5. Kumo Tabular small

There is no reference implementation to compare against, so only internal
consistency was checked, with 4 estimators.

| Dataset | `fit` + `predict` vs forward | Score |
|---|---|---|
| breast_cancer | 0.0 | accuracy 0.9825 |
| digits | 0.0 | accuracy 0.9917 |
| synthetic, 25 classes | 0.0 | accuracy 0.650 |
| diabetes | 0.0 | RMSE 55.56 |

The cached path is bit-identical to the forward pass, including the ECOC path
for 25 classes. Measured parameter counts are 27,458,266 for the classifier
and 28,466,231 for the regressor, against 27,551,618 and 28,544,991 for
TabICLv2. The scores are close to TabICLv2's on these four small test sets,
which says nothing about relative accuracy in general.

## Still open

These need a CUDA device, which this cloud session cannot reach:

- 1b-3 and 1b-4: size of the effect of `float16` autocast and of RoPE in the
  autocast dtype, against `tabicl`'s `float32` path on small tables.
- 2b-1: the fused RoPE + RMSNorm + cast kernel against the eager path.
- 1a-8: that memory-based chunking leaves results unchanged.
- Any timing. No speed-up has been measured.

`pixi run parity` on a GPU host covers the first three after changing
`device="cpu"` to `"cuda"` and wrapping the `sdm` calls in
`torch.amp.autocast("cuda", torch.float16)`.
