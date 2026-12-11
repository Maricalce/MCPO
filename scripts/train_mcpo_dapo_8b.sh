#!/usr/bin/env bash
# Launch MCPO-DAPO training on Qwen3-8B (12K response budget, Dynamic Sampling + Cosine LR).
#
# Required environment variables:
#   VERL_ROOT   Path to patched VERL repository
#   MODEL_PATH  Local path or Hugging Face ID (default: Qwen/Qwen3-8B)
#   DATA_ROOT   Directory containing {Math,Code,Science,ToolUse,Safety}/{train,test}.parquet
#   OUTPUT_DIR  Directory for logs and checkpoints (default: runs/mcpo_dapo_qwen3_8b)
#   RAY_ADDRESS Optional Ray cluster address for multi-node training (e.g., auto)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

VERL_ROOT="${VERL_ROOT:?Set VERL_ROOT to your patched VERL directory}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-8B}"
DATA_ROOT="${DATA_ROOT:-data/five_domain}"
OUTPUT_DIR="${OUTPUT_DIR:-runs/mcpo_dapo_qwen3_8b}"
NNODES="${NNODES:-2}"
N_GPUS_PER_NODE="${N_GPUS_PER_NODE:-8}"
SEED="${SEED:-42}"
MCPO_ENABLE="${MCPO_ENABLE:-True}"

mkdir -p "${OUTPUT_DIR}/logs" "${OUTPUT_DIR}/checkpoints" "${OUTPUT_DIR}/validation"

export PYTHONPATH="${REPO_ROOT}:${VERL_ROOT}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export MCPO_REQUIRE_REASONING_TAGS=1
export CODE_REWARD_REQUIRE_THINK_TAGS=1

TRAIN_FILES="[${DATA_ROOT}/Math/train.parquet,${DATA_ROOT}/Code/train.parquet,${DATA_ROOT}/Safety/train.parquet,${DATA_ROOT}/Science/train.parquet,${DATA_ROOT}/ToolUse/train.parquet]"
VAL_FILES="[${DATA_ROOT}/Math/test.parquet,${DATA_ROOT}/Code/test.parquet,${DATA_ROOT}/Safety/test.parquet,${DATA_ROOT}/Science/test.parquet,${DATA_ROOT}/ToolUse/test.parquet]"

RAY_ARGS=()
if [[ -n "${RAY_ADDRESS:-}" ]]; then
    RAY_ARGS+=("++ray_kwargs.ray_init.address=${RAY_ADDRESS}")
fi

python3 "${REPO_ROOT}/mcpo/entrypoint_dapo.py" \
    "hydra.searchpath=[file://${VERL_ROOT}/verl/trainer/config]" \
    "${RAY_ARGS[@]}" \
    "algorithm.adv_estimator=grpo" \
    "algorithm.use_kl_in_reward=False" \
    "algorithm.filter_groups.enable=True" \
    "algorithm.filter_groups.metric=seq_final_reward" \
    "algorithm.filter_groups.max_num_gen_batches=0" \
    "reward_model.reward_manager=dapo" \
    "reward_model.overlong_buffer.enable=True" \
    "reward_model.overlong_buffer.len=2048" \
    "reward_model.overlong_buffer.penalty_factor=1.0" \
    "reward_model.overlong_buffer.log=True" \
    "+reward_model.reward_kwargs.overlong_buffer_cfg.enable=True" \
    "+reward_model.reward_kwargs.overlong_buffer_cfg.len=2048" \
    "+reward_model.reward_kwargs.overlong_buffer_cfg.penalty_factor=1.0" \
    "+reward_model.reward_kwargs.overlong_buffer_cfg.log=True" \
    "+reward_model.reward_kwargs.max_resp_len=12288" \
    "data.train_files=${TRAIN_FILES}" \
    "data.val_files=${VAL_FILES}" \
    "data.train_batch_size=128" \
    "data.gen_batch_size=256" \
    "data.seed=${SEED}" \
    "data.max_prompt_length=2048" \
    "data.max_response_length=12288" \
    "data.filter_overlong_prompts=True" \
    "data.truncation=error" \
    "actor_rollout_ref.model.path=${MODEL_PATH}" \
    "actor_rollout_ref.model.use_remove_padding=True" \
    "actor_rollout_ref.model.enable_gradient_checkpointing=True" \
    "actor_rollout_ref.actor.optim.lr=1e-6" \
    "actor_rollout_ref.actor.optim.lr_scheduler_type=cosine" \
    "actor_rollout_ref.actor.optim.lr_warmup_steps=10" \
    "++actor_rollout_ref.actor.optim.min_lr_ratio=0.1" \
    "actor_rollout_ref.actor.ppo_mini_batch_size=64" \
    "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2" \
    "actor_rollout_ref.actor.use_dynamic_bsz=True" \
    "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=24576" \
    "actor_rollout_ref.actor.use_kl_loss=False" \
    "actor_rollout_ref.actor.entropy_coeff=0.0" \
    "actor_rollout_ref.actor.loss_agg_mode=token-mean" \
    "actor_rollout_ref.actor.clip_ratio_low=0.2" \
    "actor_rollout_ref.actor.clip_ratio_high=0.28" \
    "actor_rollout_ref.actor.clip_ratio_c=3.0" \
    "++actor_rollout_ref.actor.policy_loss.gradient_mcpo_enable=${MCPO_ENABLE}" \
    "++actor_rollout_ref.actor.policy_loss.gradient_mcpo_interaction=semantic_gradient" \
    "++actor_rollout_ref.actor.policy_loss.gradient_mcpo_positive_only=True" \
    "++actor_rollout_ref.actor.policy_loss.gradient_mcpo_entropy_source=old_policy" \
    "++actor_rollout_ref.actor.policy_loss.gradient_mcpo_segment_mode=entropy" \
    "++actor_rollout_ref.actor.policy_loss.gradient_mcpo_threshold_mode=quantile" \
    "++actor_rollout_ref.actor.policy_loss.gradient_mcpo_entropy_threshold=0.80" \
    "++actor_rollout_ref.actor.policy_loss.gradient_mcpo_max_segments=16" \
    "++actor_rollout_ref.actor.policy_loss.gradient_mcpo_min_segment_tokens=8" \
    "++actor_rollout_ref.actor.policy_loss.gradient_mcpo_residual_topk=32" \
    "++actor_rollout_ref.actor.policy_loss.gradient_mcpo_relation_keep_ratio=0.15" \
    "++actor_rollout_ref.actor.policy_loss.gradient_mcpo_temperature=0.25" \
    "++actor_rollout_ref.actor.policy_loss.gradient_mcpo_coef=0.035" \
    "++actor_rollout_ref.actor.policy_loss.gradient_mcpo_cross_weight=1.0" \
    "++actor_rollout_ref.actor.policy_loss.gradient_mcpo_in_weight=0.25" \
    "++actor_rollout_ref.actor.policy_loss.gradient_mcpo_bank_capacity_per_domain=32" \
    "++actor_rollout_ref.actor.policy_loss.gradient_mcpo_max_policy_age=12" \
    "++actor_rollout_ref.actor.policy_loss.gradient_mcpo_prefill_responses=8" \
    "++actor_rollout_ref.actor.policy_loss.gradient_mcpo_candidates_per_scope=16" \
    "++actor_rollout_ref.actor.policy_loss.gradient_mcpo_polarity_mode=signed" \
    "++actor_rollout_ref.actor.policy_loss.gradient_mcpo_probe_interval=5" \
    "actor_rollout_ref.rollout.name=vllm" \
    "actor_rollout_ref.rollout.n=8" \
    "actor_rollout_ref.rollout.tensor_model_parallel_size=1" \
    "actor_rollout_ref.rollout.gpu_memory_utilization=0.82" \
    "actor_rollout_ref.rollout.max_model_len=14336" \
    "actor_rollout_ref.rollout.max_num_batched_tokens=32768" \
    "actor_rollout_ref.rollout.val_kwargs.n=1" \
    "++actor_rollout_ref.rollout.val_kwargs.n_by_data_source={AIME24:16,AIME25:16}" \
    "actor_rollout_ref.rollout.val_kwargs.do_sample=True" \
    "actor_rollout_ref.rollout.val_kwargs.temperature=0.6" \
    "actor_rollout_ref.rollout.val_kwargs.top_p=0.95" \
    "trainer.nnodes=${NNODES}" \
    "trainer.n_gpus_per_node=${N_GPUS_PER_NODE}" \
    "trainer.total_training_steps=300" \
    "trainer.save_freq=50" \
    "trainer.test_freq=50" \
    "trainer.val_before_train=False" \
    "trainer.default_local_dir=${OUTPUT_DIR}/checkpoints" \
    "trainer.validation_data_dir=${OUTPUT_DIR}/validation" \
    "$@" \
    2>&1 | tee "${OUTPUT_DIR}/logs/train_$(date +%Y%m%d_%H%M%S).log"
