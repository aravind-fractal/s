#!/usr/bin/env bash
set -euo pipefail

# --- Env ---
export WANDB_API_KEY=your_wandb_api_key
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_ATTENTION_BACKEND=FLASHINFER
export HYDRA_FULL_ERROR=1

DATA_DIR_PATH=/home/aravind.s/data/train_data/grpo

RUN_ID=14B
GPU_ENV=8xH100
MODEL_ENV=qwen2.5_coder_14b
PROJECT_NAME=SQL-R1

LOG_PATH=logs/$PROJECT_NAME
MODEL_PATH='seeklhy/OmniSQL-14B'
EXPERIMENT_NAME=$GPU_ENV-$MODEL_ENV-$RUN_ID

mkdir -p "$LOG_PATH" "$LOG_PATH/$MODEL_ENV"

set -x

python -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=$DATA_DIR_PATH/train.parquet \
    data.val_files=$DATA_DIR_PATH/val.parquet \
    data.train_batch_size=16 \
    data.val_batch_size=8 \
    data.max_prompt_length=8124 \
    data.max_response_length=2048 \
    data.filter_overlong_prompts=False \
    data.truncation=error \
    data.trust_remote_code=True \
    data.return_full_prompt=True \
    actor_rollout_ref.model.path=$MODEL_PATH \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.trust_remote_code=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=2.5e-7 \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=28000 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    algorithm.norm_adv_by_std_in_grpo=False \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_p=0.95 \
    +actor_rollout_ref.rollout.max_new_tokens=512 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=4 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.3 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size=64 \
    actor_rollout_ref.ref.log_prob_micro_batch_size=64 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.kl_ctrl.kl_coef=0.001 \
    +reward.type=custom_function \
    +reward.custom_reward_function.path=/home/aravind.s/verl/verl/utils/reward_score/sql_score/rewards.py \
    +reward.custom_reward_function.name=compute_score \
    +reward.custom_reward_function.reward_kwargs='{format_reward:1.0, exec_reward:2.0, acc_reward:3.0, f1_full_credit:0.95, f1_partial_credit:0.50, limit_length:2048, difficulty_weights: {easy:1.0, medium:1.2, hard:1.5}}' \
    trainer.logger=['wandb'] \
    trainer.project_name=$PROJECT_NAME \
    trainer.experiment_name=$EXPERIMENT_NAME \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.critic_warmup=0 \
    trainer.default_local_dir=$LOG_PATH/$EXPERIMENT_NAME \
    trainer.default_hdfs_dir=null \
    trainer.save_freq=100 \
    trainer.test_freq=100 \
    trainer.total_epochs=10 \
    +trainer.log_freq=50 \
    $@ 2>&1 | tee $LOG_PATH/$MODEL_ENV/grpo_14B.log
