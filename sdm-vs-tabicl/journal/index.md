# NVIDIA structured-data-models vs. tabicl

Code analysis of how the tabular models in
[NVIDIA/structured-data-models](https://github.com/NVIDIA/structured-data-models)
differ from the reference TabICLv2 implementation in
[soda-inria/tabicl](https://github.com/soda-inria/tabicl).

The first iteration is a reading of the source code. The second runs both
implementations on CPU (`pixi run parity`).

| Iteration | Date | Content |
|---|---|---|
| [01 Code comparison](01-code-comparison/report.md) | 2026-12-02 | TabICLv2 port and Kumo Tabular small against `tabicl`: performance-only changes, changes that can alter predictions, and architectural changes, with code references. |
| [02 Parity check](02-parity-check/report.md) | 2026-12-02 | Both implementations run on CPU in `float32`. The TabICLv2 port matches `tabicl` to rounding on identical inputs; end-to-end differences equal ensemble noise. GPU-only items remain untested. |
