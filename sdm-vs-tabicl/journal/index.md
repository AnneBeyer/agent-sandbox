# NVIDIA structured-data-models vs. tabicl

Code analysis of how the tabular models in
[NVIDIA/structured-data-models](https://github.com/NVIDIA/structured-data-models)
differ from the reference TabICLv2 implementation in
[soda-inria/tabicl](https://github.com/soda-inria/tabicl).

This is a reading of the source code. No model was run, so the experiment has
no `pixi.toml`.

| Iteration | Date | Content |
|---|---|---|
| [01 Code comparison](01-code-comparison/report.md) | 2026-12-02 | TabICLv2 port and Kumo Tabular small against `tabicl`: performance-only changes, changes that can alter predictions, and architectural changes, with code references. |
