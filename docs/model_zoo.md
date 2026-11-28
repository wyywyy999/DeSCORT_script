# Models and Checkpoints

The available materials do not provide a verified public download link, so no placeholder model URLs are supplied. Specify checkpoint paths explicitly when reusing models from the original experimental machine.

| Model | Main purpose | Required supporting information |
|---|---|---|
| Foundation `DeSCORTForContrastiveLM` | General representations after pretraining | Configuration, weights, feature vocabulary, and normalization procedure |
| Representation fine-tuning model | mAP, batch effects, biological analysis, and cross-perturbation analysis | Fine-tuning data, feature set, and representation-extraction parameters |
| `DeSCORTForPerturbPrediction` | CRISPR / Compound virtual cells | Condition mappings, dimensions, feature axis, train/test split, and loss settings |

A usable Transformers model directory contains at least `config.json` and model weights. Original scripts typically save `models/` under the output directory, with intermediate training states under `checkpoint-*`. A foundation representation model directory cannot directly substitute for a perturbation checkpoint fine-tuned with Compound intersection alignment.

Record checkpoint paths and SHA-256 hashes, the training commit/snapshot, `config.json`, vocabulary checksums, and data splits. `resources/manifest.json` indexes local resources from the original project; it does not provide trained weights.
