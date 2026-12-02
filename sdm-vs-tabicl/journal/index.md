# NVIDIA structured-data-models and TabPFN vs. tabicl

Code analysis of how the tabular models in
[NVIDIA/structured-data-models](https://github.com/NVIDIA/structured-data-models)
and the default model in [PriorLabs/TabPFN](https://github.com/PriorLabs/TabPFN)
differ from the reference TabICLv2 implementation in
[soda-inria/tabicl](https://github.com/soda-inria/tabicl).

Iterations 01 and 03 are readings of the source code. Iteration 02 runs the
NVIDIA and `tabicl` implementations on CPU (`pixi run parity`).

| Iteration | Date | Content |
|---|---|---|
| [01 Code comparison](01-code-comparison/report.md) | 2026-12-02 | TabICLv2 port and Kumo Tabular small against `tabicl`: performance-only changes, changes that can alter predictions, and architectural changes, with code references. |
| [02 Parity check](02-parity-check/report.md) | 2026-12-02 | Both implementations run on CPU in `float32`. The TabICLv2 port matches `tabicl` to rounding on identical inputs; end-to-end differences equal ensemble noise. GPU-only items remain untested. |
| [03 TabPFN code comparison](03-tabpfn-code-comparison/report.md) | 2026-12-02 | TabPFN-3.5 against `tabicl`, same structure as iteration 01. It uses the TabICLv2 layout with a different cell embedding, normalization, a larger ICL stage and different heads. Not run: the weights need a licence token. |
