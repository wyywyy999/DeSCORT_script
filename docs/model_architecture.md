# Architecture Diagram and Implementation

The architecture diagram is the supplied `Figure_1_ModelFramework.png`; its documentation copy is `assets/workflow.png`.

| Diagram component | Implementation |
|---|---|
| CellProfiler / Pycytominer input processing | `preprocess/preprocess.py`, `tutorials/01_preprocess_data`; the package accepts existing morphological features rather than processing microscopy images directly |
| View sampling and masking | `DeSCORTForContrastiveLMDataCollator` in `data/collator.py` |
| Morphological value encoding | `AutoDiscretizationEmbedding` in `model/modeling_descort.py` |
| Feature-name encoding | `DescortConditionEmbeddings` |
| `[CLS]` and encoder | `DeSCORTModel`, `DeSCORTEncoder` |
| RMSNorm / Self-Attention / MoE | `DeepseekRMSNorm`, `MultiHeadAttention`, `DeepseekMoE`, `DeSCORTLayer` |
| Reconstruction, projection, and contrastive learning | `MLMHead`, `DeSCORTForContrastiveLM`, `SupConLoss` |
| Conditional perturbation generation | `DeSCORTPerturbModel`, `DeSCORTForPerturbPrediction`, `vc/*` |
| Downstream retrieval, integration, and interpretation | `mAP`, `batch`, `biological` |

The source defaults to an 8-layer encoder with hidden size 256 and 8 attention heads. MoE defaults to 8 routed experts, 4 selected experts per token, and 1 shared expert. The checkpoint's `config.json` determines the actual run configuration. Morphological-value and feature-name embeddings each undergo LayerNorm before addition; this is separate from RMSNorm inside the encoder.

The dataset scale and downstream performance shown in the diagram were not revalidated by the code reorganization. Model forward passes, losses, normalization, and metric formulas were retained from the original implementation; the diagram was not used as a reason to change them.
