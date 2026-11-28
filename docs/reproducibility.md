# Reproducibility Conventions

The reorganization did not rerun all training from the paper. Installation, synthetic CPU pipelines, existing small-sample tests, and CLI checks are documented in the historical reorganization validation report. They do not replace actual GPU training or reproduction of paper metrics.

For each experiment, save path configuration, final argv, random seeds, environment versions, model `config.json`, data splits, feature sets/order, vocabulary and condition-vector checksums, checkpoints, and output directories. Example configurations explicitly override some arguments; they are usage examples rather than the paper's final hyperparameters.

Preserve the following distinctions:

1. `DataArguments`, `ModelArguments`, model configuration, and Bash arguments have separate defaults. For example, `marginal_quantile_weight` differs between argument-class and model-configuration defaults. Record the final effective value.
2. Empty file-selection lists retain the original implementation's meaning; do not silently replace them with particular plates.
3. Biological UMAP query-neighbor analysis runs only when query genes are explicitly supplied, avoiding changes to the original workflow.
4. For virtual-cell unseen-perturbation and cross-cell-line tasks, record train/test conditions, few-shot status, control sampling, and feature axes separately.
5. Differential tests, PDS, and expression/distribution metrics on continuous morphology follow the existing `vc` definitions. State explicitly whether legacy or VCC2026 metric families are used.
6. Baselines must use the same evaluation inputs, perturbation sets, feature axes, control rules, and sample/population aggregation definitions.

Original-project output directories serve only as historical input sources. Write new experiments to the new repository's `outputs/` directory or a dedicated new external directory.
