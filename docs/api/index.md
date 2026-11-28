# Public API

The package is imported as `descort`; its source directory is `src/descort`.

```python
from descort import DeSCORTConfig, DeSCORTForContrastiveLM, DeSCORTForPerturbPrediction
from descort.data import DeSCORTForContrastiveLMDataProcessor
from descort.data.collator import DeSCORTForMaskedLMDataCollator, PerturbPredictionDataCollator
from descort.vc import MetricsEvaluator
```

`DeSCORTForContrastiveLM(config)` is used for representation training.
`from_pretrained(path)` loads the corresponding model.
`model.get_latent_embedding(**batch).logits` returns CLS embeddings of shape `[batch, hidden_size]`. This interface uses the single-view inputs `Masked_Expr`, `Feature_Name_Index_1`, and `Attention_mask`. These can be prepared with `DeSCORTForMaskedLMDataCollator`, followed by explicitly renaming `Feature_Name_Index` to `Feature_Name_Index_1`.

`DeSCORTForPerturbPrediction(config, INDEX2ESM2_Dict)` is used for virtual-cell tasks. Condition mappings, dimensions, and the feature axis must match training. `DeSCORTForMaskedLM` is a retained legacy interface with additional constructor arguments. The current pretraining and embedding workflows use `DeSCORTForContrastiveLM`; the legacy task class was not rewritten during reorganization.

| Module | Purpose |
|---|---|
| `model` | Models, configuration, output structures, and perturbation losses |
| `data` | Parquet processing, collators, and grouped samplers |
| `preprocess` | CSV conversion, feature normalization, and channel-name mapping |
| `training` | Shared `LossLoggingCallback` |
| `embedding.extract` | Shared `parse_args()` / `main()`; supports `python -m descort.embedding.extract` |
| `mAP` | Activity and sister-perturbation consistency/activity mAP |
| `batch` | Correction backends and integration metrics |
| `vc` | Conditional perturbation prediction, inference, continuous-feature metrics, replicates, and scaling |
| `biological` | PCA/UMAP, CORUM/STRING, clustering, and enrichment |

`descort.modeling_descort` is a compatibility import for `descort.model.modeling_descort`. Historical model copies are archived under `archive/legacy_models` and are not included in the installed package.
