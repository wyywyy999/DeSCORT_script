# Workflows

See the [tutorial overview](../../tutorials/README.md) for the task order and inputs/outputs.

Download and preprocessing entry points:

- [Data downloads](../../tutorials/00_download/README.md): obtain raw cpg0021, cpg0000, and cpg0016 features from the Cell Painting Gallery.
- [Preprocessing and vocabularies](../../tutorials/01_preprocess_data/README.md): CSV conversion → aggregation, normalization, clipping, and feature selection → label vocabularies → feature intersections/unions → extraction of selected-feature data.

Main pipeline: downloads → preprocessing → Parquet / vocabularies → Arrow datasets → pretraining → representation fine-tuning → embeddings → mAP / batch effects / biological interpretation.

Virtual-cell branch: normalized morphology + perturbation condition vectors + train/test splits → perturbation-prediction fine-tuning → control-driven inference → continuous-feature evaluation. CRISPR and Compound, and unseen-perturbation and cross-cell-line tasks, have explicit entry points.

Cross-perturbation analysis remains a separate task that reuses the same model, data, and extraction functions. Paper figures read result tables from completed experiments.
