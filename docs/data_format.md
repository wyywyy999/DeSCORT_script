# Data Formats and Alignment

## Parquet

Metadata columns start with `Metadata`; other columns are treated as morphological features by the original processors. Do not mix unrelated numerical or string columns into the feature columns. Specify the perturbation column with `--key_gene_column`, for example `Metadata_Foci_Barcode_MatchedTo_GeneCode` for CRISPR or `Metadata_Smiles` for Compound. Control labels may be `nontargeting`, SMILES, or another experimental label, depending on the task; they must match the vocabulary.

Feature names are mapped to integer IDs through `feature2index.pkl`, with 0 reserved for padding. The selected-feature list contains names. The current processor selects columns present in the input Parquet, the vocabulary, and the selected-feature set, preserving input column order rather than simply reordering by the list.

## Hugging Face / Arrow dataset

A directory written by `Dataset.save_to_disk` contains Arrow data and metadata. Pass the entire directory to training scripts.

| Task | Stored fields |
|---|---|
| Contrastive learning / reconstruction | `Perturb_Gene`, `Feature_expression`, `Feature_name_index`, `Perturb_Gene_Index` |
| Perturbation prediction | `Perturb_Gene`, `Perturb_expression`, `Control_expression`, `Feature_name_index`, `Perturb_Gene_Index` |

Field names are case-sensitive. Collator outputs such as `Masked_Expr`, `Feature_Name_Index_1`, and `Attention_mask` are model argument names and should not be confused with stored dataset fields.

Morphological values use 100 for padding and -100 for masking; -100 in reconstruction labels excludes that position from the loss. Effective values come from entry-point arguments and checkpoints. Reorganization did not change their meaning.

## Condition representations

Perturbation-label-to-index, index-to-condition-embedding, and name-to-embedding mappings are not interchangeable. Virtual-cell training retains the historical argument name `--index2esm2_pkl`, but the file may map IDs to ESM2, Morgan, or UniMol2 vectors. `esm2_input_dim` must match the actual vector width. Compound inference also retains argument names such as `--index2morgan_pkl` and `--smiles2index_pkl`; consult the entry point's `--help`.

## Embeddings / AnnData

Representation extraction writes Parquet retaining `Metadata*` columns, with embedding columns named `emb_0 ... emb_(hidden_size-1)`. Directory layout is affected by `--metadata_parts`; set this argument explicitly for flat input layouts.

Virtual-cell H5AD outputs contain `.X`, perturbation and control labels, `.var.feature_id`, and model/input provenance in `.uns`. Compound inference uses `population_feature_ids` and intersection alignment saved by fine-tuning; do not select a new feature axis from the test set.

Before evaluation, check feature names, IDs and order, perturbation sets, control labels, input layer, `in_sample`, and duplicate paired controls. `--strict-alignment` additionally requires matching sample IDs, order, and labels. Metric inputs are continuous morphological features; do not treat them as RNA counts or apply log1p on that assumption.
