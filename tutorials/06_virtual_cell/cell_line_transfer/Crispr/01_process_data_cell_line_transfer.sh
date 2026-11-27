#!/usr/bin/env bash
set -euo pipefail

# Process one cell line at a time. Defaults follow the HeLa DMEM CRISPR script.
# Change source, output and plate names together when processing another cell line.
SOURCE_DATA_PATHS=(
    /fse/DC/CP_data/feature_data/20210422_6W_CP257/raw_data/well_level_new/normalization_clip_data
)
# A549 source:
#
# SOURCE_DATA_PATHS=(
#     /fse/DC/CP_data/feature_data/20200805_A549_WG_Screen/raw_data/well_level_new/normalization_clip_data
# )

# Temporary shards and merged data must be separate sibling directories.
train_output_dir="/fse/DC/CP_data/feature_data/Paper_MAD_unseen_data_generation_clip/few_shot_1.9w/shot_1000/HeLa_train_data/train_data_tmp"
train_save_dir="/fse/DC/CP_data/feature_data/Paper_MAD_unseen_data_generation_clip/few_shot_1.9w/shot_1000/HeLa_train_data/train_data"
test_output_dir="/fse/DC/CP_data/feature_data/Paper_MAD_unseen_data_generation_clip/few_shot_1.9w/shot_1000/HeLa_test_data/test_data_tmp"
test_save_dir="/fse/DC/CP_data/feature_data/Paper_MAD_unseen_data_generation_clip/few_shot_1.9w/shot_1000/HeLa_test_data/test_data"

gene2index_pkl="/fse/home/wangyongyan/Project/CellPainting/DeSCORT/common_files/ESM2_files/gene2index_21611.pkl"
esm2_dict_pkl="/fse/home/wangyongyan/Project/CellPainting/DeSCORT/common_files/ESM2_files/ESM2_pert_features_with_nontargeting.pkl"
feature2index_pkl="/fse/home/wangyongyan/Project/CellPainting/DeSCORT/common_files/feature_vocab/feature2index_vocabulary_7366.pkl"
need_feature_list_pkl="/fse/home/wangyongyan/Project/CellPainting/Final_well_level_new_LLM/common_files/04_new_data_generation/intersection_columns_1107.pkl"

# Train/test use the same CP257 source, split by the two gene lists.
train_gene_list_pkl="/fse/home/wangyongyan/Project/CellPainting/DeSCORT/common_files/06_vc/random_gene_list/few_shot_1.9w/gene_1000_train.pkl"
test_gene_list_pkl="/fse/home/wangyongyan/Project/CellPainting/DeSCORT/common_files/06_vc/random_gene_list/few_shot_1.9w/gene_1000_test.pkl"
key_gene_column=Metadata_Foci_Barcode_MatchedTo_GeneCode
control_key_word=nontargeting
train_data_names=(CP257A CP257B CP257D CP257F CP257H)
test_data_names=("${train_data_names[@]}")
# train_data_names=()
# Use train_data_names=() to select every parquet file under SOURCE_DATA_PATHS.

nproc="${NPROC:-1}"
merge_nproc="${MERGE_NPROC:-2}"
verbosity=1
SCRIPT=01_process_data.py
DATAPARAMS=(
    --source_data_paths "${SOURCE_DATA_PATHS[@]}"
    --train_output_dir "$train_output_dir"
    --train_save_dir "$train_save_dir"
    --test_output_dir "$test_output_dir"
    --test_save_dir "$test_save_dir"
    --test_gene_list_pkl "$test_gene_list_pkl"
    --gene2index_pkl "$gene2index_pkl"
    --esm2_dict_pkl "$esm2_dict_pkl"
    --feature2index_pkl "$feature2index_pkl"
    --need_feature_list_pkl "$need_feature_list_pkl"
    --key_gene_column "$key_gene_column"
    --control_key_word "$control_key_word"
    --nproc "$nproc"
    --merge_nproc "$merge_nproc"
    --verbosity "$verbosity"
)
if [[ -n "$train_gene_list_pkl" ]]; then
    DATAPARAMS+=(--train_gene_list_pkl "$train_gene_list_pkl")
fi
if ((${#train_data_names[@]})); then
    DATAPARAMS+=(--train_data_names "${train_data_names[@]}")
fi
if ((${#test_data_names[@]})); then
    DATAPARAMS+=(--test_data_names "${test_data_names[@]}")
fi
python "$SCRIPT" "${DATAPARAMS[@]}" "$@"
