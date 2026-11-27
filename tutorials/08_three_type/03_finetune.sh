#!/bin/bash

# train_dataset_path='/fse/DC/CP_data/feature_data/MAD_merged_data_NNLLM/BacthCorrection/cpg0021_cpg0000/train_merged_data'
# train_dataset_path='/fse/DC/CP_data/feature_data/MAD_merged_data_NNLLM/intersection_data/paper_well_level_new_1_99_clip/cpg0016/batch_effect/train_merged_data'
# train_dataset_path='/fse/DC/CP_data/feature_data/MAD_merged_data_NNLLM/intersection_data/paper_well_level_new_1_99_clip/cpg0021/cpg0021_A549_DMEM/train_merged_data'
train_dataset_path='/fse/DC/CP_data/feature_data/MAD_merged_data_NNLLM/intersection_data/paper_well_level_new_1_99_clip/cpg0000_three_type/A549/all_data'
# train_dataset_path='/fse/DC/CP_data/feature_data/MAD_merged_data_NNLLM/intersection_data/well_level_new_1_99_clip/Targert_1_Compound/train_merged_data'
# train_dataset_path='/fse/DC/CP_data/feature_data/all_merged_data_select_feature_intersection/normaliztion_data_chunk/A549/A549_merged_data'
output_dir="/fse/DC/CP_data/feature_data/benchmark_MAD_output/All_MAD_model/paper_model/08_three_type/cpg0000_A549_three_type_test_epochs"
deepspeed_config="/fse/home/wangyongyan/Project/CellPainting/DeSCORT/tutorials/08_three_type/ds_zeors2.json"
pretrianed_model_path='/fse/DC/CP_data/feature_data/benchmark_MAD_output/All_MAD_model/paper_model/foundation_model/DeSCORT_layernorm/models'
# Check the mean train loss once per epoch; 300 epochs remains the upper limit.
train_loss_early_stopping=True
train_loss_patience=10
train_loss_min_delta=0.01
# pretrianed_model_path='/fse/DC/CP_data/feature_data/benchmark_MAD_output/All_MAD_model/foundation_model/feature_1024_0.3_mlm_autoembedding_3epochs_well_level_clip_cpg0021_mlm_contrastive_first_stage/models'


MODELPARAMS="
    --hidden_size=256 \
    --bias=True \
    --pretraining_tp=1 \
    --hidden_act="silu" \
    --max_seq_len=1024 \
    --bin_num=10 \
    --bin_alpha=1 \
    --mask_token_value=-100 \
    --pad_token_value=100 \
    --temperature=1.0 \
    --feature_name_vocab_size=7366\
    --pad_token_id=0 \
    --num_attention_heads=8 \
    --attention_dropout=0.0 \
    --n_routed_experts=8 \
    --first_k_dense_replace=0 \
    --moe_layer_freq=1 \
    --num_experts_per_tok=4 \
    --moe_intermediate_size=1024 \
    --n_shared_experts=1 \
    --intermediate_size=1024 \
    --scoring_func="softmax" \
    --seq_aux=True \
    --aux_loss_alpha=0.001 \
    --norm_topk_prob=True \
    --rms_norm_eps=1e-6 \
    --n_layers=8 \
    --hidden_dropout=0.1 \
    --initializer_range=0.02
"

DATAPARAMS="
    --train_dataset_path=$train_dataset_path \
    --mlm_probability=0.3 \
    --do_mlm=True \
    --mask_value=-100 \
    --pad_value=100 \
    --max_length=1024 \
    --sampling=True\
    --keep_first_n_tokens=0
"

FINETUNEPARAMS="
    --pretrianed_model_path=$pretrianed_model_path \
        "

TRAINPARAMS="
    --do_train=True \
    --do_eval=False \
    --seed=42 \
    --output_dir=$output_dir \
    --overwrite_output_dir=True \
    --report_to="tensorboard" \
    --logging_strategy=epoch \
    --logging_first_step=False \
    --logging_nan_inf_filter=False \
    --train_loss_early_stopping=$train_loss_early_stopping \
    --train_loss_patience=$train_loss_patience \
    --train_loss_min_delta=$train_loss_min_delta \
    --gradient_accumulation_steps=3 \
    --num_train_epochs=300 \
    --per_device_train_batch_size=64 \
    --learning_rate=1e-3 \
    --lr_scheduler_type="cosine" \
    --warmup_ratio=0.1 \
    --weight_decay=0 \
    --max_grad_norm=1.0 \
    --optim="adamw_torch" \
    --save_steps=0.5 \
    --bf16=True \
    --dataloader_pin_memory=True \
    --dataloader_prefetch_factor=2 \
    --dataloader_num_workers=4 \
    --dataloader_persistent_workers=True \
    --ddp_find_unused_parameters=True \
    --gradient_checkpointing=False \
    --remove_unused_columns=False "

RADOM_PORT=$(shuf -i 1024-65535 -n 1)
echo "Master port: $RADOM_PORT"


# python "/fse/home/wangyongyan/Project/CellPainting/DeSCORT/other_model/DeSCORT/tutorials/08_three_type/03_finetune.py" $MODELPARAMS $DATAPARAMS $FINETUNEPARAMS $TRAINPARAMS

# # deepspeed
deepspeed --include=localhost:3,6 --master_port=$RADOM_PORT "03_finetune.py" \
    --deepspeed=$deepspeed_config \
    $MODELPARAMS \
    $DATAPARAMS \
    $FINETUNEPARAMS \
    $TRAINPARAMS "$@"
