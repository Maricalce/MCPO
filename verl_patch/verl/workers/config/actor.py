# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass, field
from typing import Any, Optional

from omegaconf import MISSING

from verl.base_config import BaseConfig
from verl.trainer.config import CheckpointConfig
from verl.utils.profiler.config import ProfilerConfig

from .engine import FSDPEngineConfig, McoreEngineConfig
from .model import HFModelConfig
from .optimizer import OptimizerConfig

__all__ = ["PolicyLossConfig", "RouterReplayConfig", "ActorConfig", "FSDPActorConfig", "McoreActorConfig"]


@dataclass
class RouterReplayConfig(BaseConfig):
    """Configuration for router replay in MoE models.

    This configuration controls the routing behavior for Mixture of Experts (MoE) models,
    allowing for deterministic training through route recording and replay.

    Args:
        mode (str): Router replay mode. Options: 'disabled', 'R2', 'R3'.
            - 'disabled': No router replay functionality
            - 'R2': Use Router Replay routing strategy
            - 'R3': Use Rollout Router Replay routing strategy
        record_file (Optional[str]): File path to save recorded routing decisions.
            Required when mode is 'record', 'R2', or 'R3'.
        replay_file (Optional[str]): File path to load recorded routing decisions for replay.
            Required when mode is 'replay'.
    """

    mode: str = "disabled"
    record_file: Optional[str] = None
    replay_file: Optional[str] = None

    def __post_init__(self):
        """Validate router replay configuration."""
        valid_modes = ["disabled", "R2", "R3"]
        if self.mode not in valid_modes:
            raise ValueError(f"Invalid router_replay mode: {self.mode}. Must be one of {valid_modes}")


@dataclass
class PolicyLossConfig(BaseConfig):
    """Configuration for policy loss computation.

    The inheritance from BaseConfig provides omegaconf.DictConfig-like interface for a dataclass config.

    Args:
        loss_mode (str): Loss function mode. Options: 'vanilla', 'clip-cov', 'kl-cov', 'gpg', 'real', 'dp_mcpo_pc'.
        clip_cov_ratio (float): Ratio of tokens to be clipped for clip-cov loss.
        clip_cov_lb (float): Lower bound for clip-cov loss.
        clip_cov_ub (float): Upper bound for clip-cov loss.
        kl_cov_ratio (float): Ratio of tokens to be applied KL penalty for kl-cov loss.
        ppo_kl_coef (float): KL divergence penalty coefficient.
        real_delta (float): REAL/EARL policy loss 的阈值（用于 pg_clipfrac 指标）。
        real_tau (float): REAL/EARL policy loss 的温度系数（circle-loss 风格项）。
        real_positive_reward_threshold (float): REAL 正样本判定阈值（seq_level_rewards >= 该值为正样本）。
        dp_mcpo_pc_*: DP-MCPO posterior-competition loss hyperparameters.
        flow_mcpo_*: Flow-MCPO prompt/source-aware calibration hyperparameters.
    """

    loss_mode: str = "vanilla"
    clip_cov_ratio: float = 0.0002
    clip_cov_lb: float = 1.0
    clip_cov_ub: float = 5.0
    kl_cov_ratio: float = 0.0002
    ppo_kl_coef: float = 0.1
    # REAL/EARL (loss_mode="real")
    real_delta: float = 1e-4
    real_tau: float = 1.0
    real_positive_reward_threshold: float = 1.0
    # DP-MCPO posterior-competition (loss_mode="dp_mcpo_pc")
    # q*_i \propto exp(a^r_i/tau_reward) * (k_i + eps)^beta
    # p_i = softmax(s_i/tau_policy), optional anchor logits included in both q* and p.
    dp_mcpo_pc_tau_reward: float = 1.0
    dp_mcpo_pc_tau_policy: float = 1.0
    dp_mcpo_pc_beta: float = 1.0
    dp_mcpo_pc_tau_dp: float = 1.0
    dp_mcpo_pc_tau_pc: float = 1.0
    dp_mcpo_pc_tau_sd: float = 1.0
    dp_mcpo_pc_gate_eps: float = 1e-8
    dp_mcpo_pc_reward_eps: float = 1e-6
    dp_mcpo_pc_norm_reward_by_std: bool = True
    dp_mcpo_pc_anchor_enable: bool = True
    dp_mcpo_pc_anchor_logit: float = 0.0
    # Online meta-learning switch (additive regularizer; does not change base policy loss when disabled)
    meta_enable: bool = False
    # Weight for the meta regularization loss
    meta_beta: float = 0.0
    # Support split ratio for per-source support/query partition inside a micro-batch
    meta_support_ratio: float = 0.6
    # Source classification temperature
    meta_temperature: float = 0.2
    # In ConML-style meta objective, coefficient for inter-source prototype coupling term.
    # Larger value enforces stronger cross-source decoupling pressure.
    meta_source_coef: float = 1.0
    # In ConML-style meta objective, coefficient for intra-source consistency term.
    meta_proto_coef: float = 1.0
    # EMA momentum for source prototype memory bank
    meta_proto_momentum: float = 0.9
    # Max response tokens used to build sequence representation for meta regularization
    meta_max_tokens: int = 256
    # Feature source for meta regularization sequence representation:
    # - "embedding": token embedding average over response tokens (lightweight)
    # - "last_layer": final hidden-state average over response tokens (semantic)
    meta_repr_type: str = "embedding"
    # If true, when meta_repr_type="last_layer" fails, fallback to embedding repr.
    meta_repr_allow_fallback: bool = True
    # Scope for meta regularization context:
    # - "micro_batch": compute support/query split inside each micro-batch
    # - "mini_batch": compute support/query split on the whole PPO mini-batch
    meta_scope: str = "micro_batch"
    # Batch-level outer-loop reweighting (Route-2 initial strategy)
    # When enabled, the actor applies outer-loop weighting to policy gradient loss.
    # `outer_mode="ema"` keeps the old source-level EMA scalar reweighting.
    # `outer_mode="meta_gradient"` enables learnable sample-wise weights.
    outer_enable: bool = False
    outer_mode: str = "ema"
    # Whether to use prototype/source meta statistics to form outer score.
    outer_use_meta_stats: bool = True
    # Coefficients for outer score z = c1*source_ce + c2*proto_mse + c3*zero_ratio + c4*forget_score
    outer_source_coef: float = 1.0
    outer_proto_coef: float = 1.0
    outer_zero_coef: float = 1.0
    outer_forget_coef: float = 1.0
    # Threshold for "zero-advantage" ratio on sequence-level advantages
    outer_zero_adv_threshold: float = 1e-6
    # Temperature for source-weight normalization
    outer_temperature: float = 1.0
    # EMA momentum used for running source scores/signals
    outer_ema: float = 0.9
    # Clamp range for outer pg scaling
    outer_weight_min: float = 0.5
    outer_weight_max: float = 2.0
    # Meta-gradient controller (for outer_mode="meta_gradient")
    outer_controller_lr: float = 1e-4
    outer_controller_hidden_dim: int = 64
    outer_source_embed_dim: int = 16
    outer_max_sources: int = 4096
    outer_weight_uniform_mix: float = 0.05
    outer_meta_query_ratio: float = 0.4
    # Scope for meta-gradient weighting:
    # - "micro_batch": compute/sample weights per micro-batch (legacy)
    # - "mini_batch": compute/sample weights on the whole logical PPO mini-batch
    outer_meta_scope: str = "mini_batch"
    # Outer objective coefficients:
    # utility_i = hard_coef * z(seq_pg_loss_i) - pc_coef * z(pc_i) - sd_coef * z(sd_i)
    # controller minimizes: -E_q[w_i * utility_i] - entropy_coef * H(w_q)
    outer_meta_hard_coef: float = 1.0
    outer_meta_pc_coef: float = 0.5
    outer_meta_sd_coef: float = 0.5
    outer_meta_entropy_coef: float = 0.01
    outer_meta_loss_coef: float = 1.0
    # ConML-guided meta objective coefficients (compatible with old fields above).
    # objective ~= -E_q[w_i * (rl_coef*z(pg_i) + in_coef*z(1-pc_i) + out_coef*z(-sd_i))]
    #               + out_coef * proto_coupling + bal_coef * source_balance - entropy_coef * H(w_q)
    outer_conml_rl_coef: float = 1.0
    outer_conml_in_coef: float = 0.5
    outer_conml_out_coef: float = 0.5
    outer_conml_bal_coef: float = 0.2
    outer_conml_entropy_coef: float = 0.01
    # MCPO module (temporary inner fast-weight adaptation + single outer optimizer step)
    mcpo_enable: bool = False
    # sequence representation type for MCPO contrastive objective
    mcpo_repr_type: str = "log_prob"
    # support ratio in one logical mini-batch task split
    mcpo_support_ratio: float = 0.6
    # when true, trainer performs support rollout -> temporary inner adaptation
    # -> fresh query rollout under theta' -> single outer update on original theta.
    # This is the closest path to RL-MAML's Algorithm 3 in the current verl architecture.
    mcpo_resample_query: bool = True
    # inner-loop step size alpha; when None, fallback to the actor optimizer group's lr.
    mcpo_inner_lr: Optional[float] = None
    # outer meta loss weight beta in L_total = L_q + beta * L_contrastive (+ optional KL)
    mcpo_meta_beta: float = 0.1
    # coefficients in L_contrastive = in_coef * d_in + out_coef * d_out
    mcpo_in_coef: float = 1.0
    mcpo_out_coef: float = 1.0
    # Flow-MCPO module (learnable Z_phi(x,s) calibration head)
    flow_mcpo_enable: bool = False
    flow_mcpo_repr_type: str = "last_layer"
    flow_mcpo_source_embed_dim: int = 32
    flow_mcpo_z_hidden_dim: int = 1024
    flow_mcpo_z_layers: int = 2
    flow_mcpo_z_dropout: float = 0.0
    flow_mcpo_z_loss_coef: float = 1.0
    flow_mcpo_z_huber_delta: float = 1.0
    flow_mcpo_max_sources: int = 4096
    flow_mcpo_log_z_micro_batch_size: int = 64
    flow_mcpo_max_tokens: int = 256
    # Causal-MCPO auxiliary loss (additive to policy loss)
    causal_mcpo_aux_enable: bool = False
    causal_mcpo_aux_coef: float = 0.1
    causal_mcpo_aux_loss_type: str = "bce"
    # Atomic MCPO: additive token-level contrastive reverse-KL objective.
    atomic_mcpo_enable: bool = False
    atomic_mcpo_coef: float = 0.1
    atomic_mcpo_same_scope_weight: float = 0.25
    atomic_mcpo_cross_scope_weight: float = 1.0
    # One-sided transfer remains active when only one verifier polarity is
    # available at an anchor token. Positive teachers attract with reverse KL;
    # negative teachers repel only until the requested reverse-KL margin.
    atomic_mcpo_unpaired_positive_weight: float = 0.2
    atomic_mcpo_unpaired_negative_weight: float = 0.1
    atomic_mcpo_unpaired_negative_margin: float = 0.02
    # Backward-compatible alias for older launch scripts.
    atomic_mcpo_unpaired_cross_positive_weight: float = 0.2
    atomic_mcpo_topk: int = 16
    atomic_mcpo_temperature: float = 0.05
    atomic_mcpo_smoothing: float = 1e-6
    atomic_mcpo_positive_reward_threshold: float = 0.0
    atomic_mcpo_bank_capacity_per_domain_outcome: int = 48
    atomic_mcpo_max_policy_age: int = 8
    atomic_mcpo_max_teacher_tokens: int = 3072
    atomic_mcpo_reasoning_only: bool = False
    # Reproduce the completed 516-step v18 event/loss semantics.
    atomic_mcpo_v18_compat: bool = True
    # "entropy_peak" is the legacy token-radius selector; "natural_step"
    # selects high-entropy natural reasoning paths without another forward.
    atomic_mcpo_fragment_mode: str = "natural_step"
    atomic_mcpo_reasoning_step_top_fraction: float = 0.25
    atomic_mcpo_index_probe_tokens: int = 2
    atomic_mcpo_max_candidates_per_token: int = 64
    atomic_mcpo_token_matches_per_polarity: int = 8
    atomic_mcpo_cross_token_matches_per_polarity: int = 4
    atomic_mcpo_min_token_similarity: float = -8.0
    atomic_mcpo_min_example_length: int = 4
    atomic_mcpo_cross_min_example_length: int = 4
    atomic_mcpo_max_anchor_gap: int = 4
    atomic_mcpo_max_source_gap: int = 6
    atomic_mcpo_max_gap_ratio: float = 3.0
    atomic_mcpo_min_alignment_density: float = 0.25
    atomic_mcpo_cross_max_anchor_gap: int = 6
    atomic_mcpo_cross_max_source_gap: int = 8
    atomic_mcpo_cross_max_gap_ratio: float = 4.0
    atomic_mcpo_cross_min_alignment_density: float = 0.15
    atomic_mcpo_max_examples_per_polarity: int = 16
    atomic_mcpo_max_examples_per_domain: int = 4
    atomic_mcpo_min_cross_domain_examples_per_polarity: int = 4
    atomic_mcpo_max_teachers_per_token: int = 16
    atomic_mcpo_min_cross_domain_teachers_per_polarity: int = 1
    atomic_mcpo_ambiguity_margin: float = 0.05
    atomic_mcpo_overlap_iou: float = 0.8
    atomic_mcpo_length_bonus: float = 0.005
    atomic_mcpo_log_examples_per_step: int = 4
    atomic_mcpo_log_interval: int = 1
    atomic_mcpo_context_words: int = 100
    atomic_mcpo_loss_context_radius: int = 0
    atomic_mcpo_loss_context_decay: float = 0.5
    atomic_mcpo_sequence_token_weight: float = 0.35
    atomic_mcpo_entropy_focus_enable: bool = True
    atomic_mcpo_entropy_high_quantile: float = 0.80
    atomic_mcpo_entropy_low_quantile: float = 0.50
    atomic_mcpo_entropy_smooth_window: int = 3
    atomic_mcpo_entropy_peak_window: int = 2
    atomic_mcpo_entropy_stop_patience: int = 3
    atomic_mcpo_entropy_min_span_length: int = 4
    atomic_mcpo_entropy_max_span_length: int = 64
    atomic_mcpo_entropy_max_spans_per_response: int = 32
    atomic_mcpo_entropy_min_drop: float = 0.05
    atomic_mcpo_entropy_peak_match_radius: int = 4
    atomic_mcpo_entropy_core_fraction: float = 0.35
    atomic_mcpo_allow_atomic_fallback: bool = True
    # A selected local structure authenticates its full source rollout. Current
    # uncertain tokens can then retrieve compatible distributions anywhere in
    # those positive/negative rollouts without positional alignment.
    atomic_mcpo_rollout_teacher_expansion_enable: bool = False
    atomic_mcpo_rollout_teacher_max_sources_per_polarity: int = 4
    atomic_mcpo_rollout_teacher_max_anchor_tokens: int = 32
    atomic_mcpo_rollout_teacher_candidates_per_source: int = 32
    atomic_mcpo_rollout_teacher_matches_per_source: int = 1
    atomic_mcpo_rollout_teacher_weight: float = 0.5
    atomic_mcpo_exclude_same_prompt: bool = True
    atomic_mcpo_exclude_near_duplicate_prompts: bool = True
    atomic_mcpo_min_content_words: int = 3
    atomic_mcpo_prompt_copy_min_tokens: int = 8
    atomic_mcpo_prompt_copy_max_ratio: float = 0.5
    # Run sparse teacher-bank matching on the rollout-visible CUDA devices.
    atomic_mcpo_gpu_enable: bool = True
    atomic_mcpo_max_anchors_per_step: int = 128
    atomic_mcpo_gpu_chunk_positions: int = 256
    # Final MCPO: entropy-defined segments + signed output-gradient interactions.
    gradient_mcpo_enable: bool = False
    gradient_mcpo_coef: float = 0.05
    gradient_mcpo_cross_weight: float = 1.0
    gradient_mcpo_in_weight: float = 0.25
    gradient_mcpo_temperature: float = 0.10
    gradient_mcpo_logit_scaling: str = "none"
    gradient_mcpo_pair_mining: str = "signed_top"
    gradient_mcpo_shuffle_mode: str = "legacy"
    gradient_mcpo_fixed_logit_scale: float = 5e-8
    gradient_mcpo_min_reference_strength: float = 0.05
    gradient_mcpo_pairs_per_polarity: int = 4
    # Raw retains the first-order transfer quantity; cosine is used for stable mining/logits.
    gradient_mcpo_score_mode: str = "cosine"
    # Main setting: response-relative entropy quantile; alternatives are ablations.
    gradient_mcpo_segment_mode: str = "entropy"
    gradient_mcpo_entropy_source: str = "actor"
    gradient_mcpo_threshold_mode: str = "quantile"
    gradient_mcpo_entropy_threshold: float = 0.80
    gradient_mcpo_max_segments: int = 8
    gradient_mcpo_min_segment_tokens: int = 8
    # Fixed TensorSketch dimension for the output-gradient proxy.
    gradient_mcpo_sketch_dim: int = 256
    gradient_mcpo_sketch_seed: int = 17
    gradient_mcpo_interaction: str = "sgs"
    gradient_mcpo_positive_only: bool = False
    gradient_mcpo_readout_bank_mib: int = 512
    gradient_mcpo_group_size: int = 8
    gradient_mcpo_residual_topk: int = 32
    gradient_mcpo_bank_capacity_per_domain: int = 32
    gradient_mcpo_max_policy_age: int = 8
    gradient_mcpo_candidates_per_scope: int = 16
    gradient_mcpo_prefill_responses: int = 0
    gradient_mcpo_prefill_control_path: str | None = None
    # Fraction retained independently in positive and negative signed relation pools.
    gradient_mcpo_relation_keep_ratio: float = 0.20
    # How signed relations enter training: "gate" uses no-grad scores to reweight
    # the PG update per segment; "contrastive" backprops a differentiable InfoNCE
    # loss through the target sketch (requires a distribution anchor to be safe).
    gradient_mcpo_usage: str = "contrastive"
    # Gate modulation strength: token PG weights become 1 + beta * (supportive - competing).
    gradient_mcpo_gate_beta: float = 0.25
    gradient_mcpo_interaction_margin: float = 0.05
    gradient_mcpo_polarity_mode: str = "signed"
    # CUDA synchronization is disabled by default; enable only for cost profiling.
    gradient_mcpo_profile: bool = False
    gradient_mcpo_probe_interval: int = 0
    # Optional structured case-study probes for signed segment relations.
    gradient_mcpo_case_logging: bool = False
    gradient_mcpo_case_log_interval: int = 25
    gradient_mcpo_case_examples_per_bucket: int = 2
    gradient_mcpo_case_context_tokens: int = 64
    gradient_mcpo_case_max_chars: int = 2000
    # MDC-MCPO: hierarchical multi-domain contrastive loss (additive to policy loss; GRPO advantage unchanged)
    mdc_mcpo_cl_enable: bool = False
    mdc_mcpo_cl_coef: float = 0.1
    mdc_mcpo_cl_gamma: float = 0.5
    mdc_mcpo_cl_temperature: float = 0.1
    mdc_mcpo_proj_dim: int = 256
    mdc_mcpo_proj_hidden_dim: int = 256
    mdc_mcpo_positive_reward_threshold: float = 0.0
    # MDC-MCPO contrastive scope: 'micro_batch' (default) or 'mini_batch'
    mdc_mcpo_cl_scope: str = "mini_batch"
    # If True, mini-batch CL pool uses rollout-cached mdc_last_token_repr (faster but stale vs current θ).
    # Default False: re-forward the actor at pool-build time so pool and anchor live in the same representation.
    mdc_mcpo_cl_pool_use_rollout_repr: bool = False
    # CRC (adv_estimator=crc): accumulate micro PG losses + concat hiddens; one CL backward per PPO mini-batch.
    crc_cl_end_minibatch: bool = False
    # Cross-domain InfoNCE-style sub-weights inside MDC contrastive (see dp_actor._compute_mdc_mcpo_contrastive_loss).
    mdc_mcpo_cross_attr_coef: float = 0.5
    mdc_mcpo_cross_sep_coef: float = 0.1
    # Warmup: first N PPO mini-batch optimizer steps use GRPO/PG (+ entropy if enabled) on the full actor, while
    # contrastive still runs with encoder detached so CL gradients go mainly to mdc_mcpo_projector (no flow/causal/KL).
    mdc_mcpo_cl_warmup_batches: int = 0
    # MGS switch: apply task-conditioned gradient surgery (layer-wise PCGrad) before optimizer step.
    mgs_enable: bool = False
    # Task key for grouping gradients before surgery: ability | data_source | source_id.
    mgs_task_key: str = "ability"


@dataclass
class ActorConfig(BaseConfig):
    """Configuration for actor model training.

    The inheritance from BaseConfig provides omegaconf.DictConfig-like interface for a dataclass config.

    Args:
        strategy (str): Training strategy. Must be specified.
        ppo_mini_batch_size (int): Mini-batch size for PPO training.
        ppo_micro_batch_size (Optional[int]): Micro-batch size for PPO training.
            If None, uses ppo_micro_batch_size_per_gpu.
        ppo_micro_batch_size_per_gpu (Optional[int]): Micro-batch size per GPU for PPO training.
        use_dynamic_bsz (bool): Whether to use dynamic batch sizing.
        ppo_max_token_len_per_gpu (int): Maximum token length per GPU for PPO training.
        clip_ratio (float): PPO clipping ratio for policy loss.
        clip_ratio_low (float): Lower bound for PPO clipping ratio.
        clip_ratio_high (float): Upper bound for PPO clipping ratio.
        policy_loss (PolicyLossConfig): Configuration for policy loss computation.
        clip_ratio_c (float): Clipping ratio for critic loss.
        loss_agg_mode (str): Loss aggregation mode. Options: 'token-mean', 'seq-mean-token-sum',
            'seq-mean-token-mean', 'seq-mean-token-sum-norm', 'graph-mean'.
        loss_scale_factor (Optional[int]): Scale factor for 'seq-mean-token-sum-norm' loss aggregation mode.
            If None, uses response_length. Set to a constant to ensure consistent normalization.
        entropy_coeff (float): Entropy coefficient for regularization.
        tau_pos (float): Positive tau for SAPO smoothing (>= 1.0 keeps rewards stable).
        tau_neg (float): Negative tau for SAPO smoothing (> tau_pos for asymmetry).
        use_kl_loss (bool): Whether to use KL divergence loss.
        use_torch_compile (bool): Whether to use torch.compile for optimization.
        kl_loss_coef (float): KL divergence loss coefficient.
        kl_loss_type (str): Type of KL loss to use.
        ppo_epochs (int): Number of PPO epochs per training step.
        shuffle (bool): Whether to shuffle data during training.
        checkpoint (CheckpointConfig): Configuration for checkpointing.
        optim (OptimizerConfig): Configuration for optimizer.
        use_fused_kernels (bool): Whether to use custom fused kernels (e.g., FlashAttention, fused MLP).
        data_loader_seed (int): Seed for data loader. If None, uses global seed.
        router_replay (RouterReplayConfig): Configuration for router replay in MoE models.
    """

    _mutable_fields = BaseConfig._mutable_fields | {
        "ppo_mini_batch_size",
        "ppo_micro_batch_size",
        "ppo_micro_batch_size_per_gpu",
        "ppo_infer_micro_batch_size_per_gpu",
        "engine",
        "model_config",
    }

    strategy: str = MISSING
    ppo_mini_batch_size: int = 256
    ppo_micro_batch_size: Optional[int] = None  # deprecate
    ppo_micro_batch_size_per_gpu: Optional[int] = None
    ppo_infer_micro_batch_size_per_gpu: Optional[int] = None
    use_dynamic_bsz: bool = False
    ppo_max_token_len_per_gpu: int = 16384
    ppo_infer_max_token_len_per_gpu: int = 16384
    clip_ratio: float = 0.2
    clip_ratio_low: float = 0.2
    clip_ratio_high: float = 0.2
    freeze_vision_tower: bool = False
    policy_loss: PolicyLossConfig = field(default_factory=PolicyLossConfig)
    clip_ratio_c: float = 3.0
    loss_agg_mode: str = "token-mean"
    loss_scale_factor: Optional[int] = None
    entropy_coeff: float = 0
    tau_pos: float = 1.0
    tau_neg: float = 1.05
    calculate_entropy: bool = False
    use_kl_loss: bool = False
    use_torch_compile: bool = True
    kl_loss_coef: float = 0.001
    kl_loss_type: str = "low_var_kl"
    ppo_epochs: int = 1
    shuffle: bool = False
    data_loader_seed: int = 1
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    optim: OptimizerConfig = field(default_factory=OptimizerConfig)
    use_fused_kernels: bool = False
    profiler: ProfilerConfig = field(default_factory=ProfilerConfig)
    engine: BaseConfig = field(default_factory=BaseConfig)
    rollout_n: int = MISSING  # must be override by sampling config
    model_config: HFModelConfig = field(default_factory=BaseConfig)
    router_replay: RouterReplayConfig = field(default_factory=RouterReplayConfig)

    # Store global batch info for loss aggregation:
    # dp_size: data parallel size
    # batch_num_tokens: number of valid tokens in global batch
    # global_batch_size: global batch size
    global_batch_info: dict = field(default_factory=dict)

    def __post_init__(self):
        """Validate actor configuration parameters."""
        assert self.strategy != MISSING
        assert self.rollout_n != MISSING
        if not self.use_dynamic_bsz:
            if self.ppo_micro_batch_size is not None and self.ppo_micro_batch_size_per_gpu is not None:
                raise ValueError(
                    "[actor] You have set both 'actor.ppo_micro_batch_size' AND 'actor.ppo_micro_batch_size_per_gpu'. "
                    "Please remove 'actor.ppo_micro_batch_size' because only '*_ppo_micro_batch_size_per_gpu' is "
                    "supported (the former is deprecated)."
                )
            else:
                assert not (self.ppo_micro_batch_size is None and self.ppo_micro_batch_size_per_gpu is None), (
                    "[actor] Please set at least one of 'actor.ppo_micro_batch_size' or "
                    "'actor.ppo_micro_batch_size_per_gpu' if use_dynamic_bsz is not enabled."
                )

        valid_loss_agg_modes = [
            "token-mean",
            "seq-mean-token-sum",
            "seq-mean-token-mean",
            "seq-mean-token-sum-norm",
            "graph-mean",
        ]
        if self.loss_agg_mode not in valid_loss_agg_modes:
            raise ValueError(f"Invalid loss_agg_mode: {self.loss_agg_mode}")

    def validate(self, n_gpus: int, train_batch_size: int, model_config: dict = None):
        """Validate actor configuration with runtime parameters."""
        if not self.use_dynamic_bsz:
            if train_batch_size < self.ppo_mini_batch_size:
                raise ValueError(
                    f"train_batch_size ({train_batch_size}) must be >= "
                    f"actor.ppo_mini_batch_size ({self.ppo_mini_batch_size})"
                )

            sp_size = getattr(self, "ulysses_sequence_parallel_size", 1)
            if self.ppo_micro_batch_size is not None:
                if self.ppo_mini_batch_size % self.ppo_micro_batch_size != 0:
                    raise ValueError(
                        f"ppo_mini_batch_size ({self.ppo_mini_batch_size}) must be divisible by "
                        f"ppo_micro_batch_size ({self.ppo_micro_batch_size})"
                    )
                if self.ppo_micro_batch_size * sp_size < n_gpus:
                    raise ValueError(
                        f"ppo_micro_batch_size ({self.ppo_micro_batch_size}) * "
                        f"ulysses_sequence_parallel_size ({sp_size}) must be >= n_gpus ({n_gpus})"
                    )

    @staticmethod
    def _check_mutually_exclusive(mbs, mbs_per_gpu, name: str):
        """Validate mutually exclusive micro batch size configuration options."""
        param = "ppo_micro_batch_size"
        param_per_gpu = f"{param}_per_gpu"

        if mbs is None and mbs_per_gpu is None:
            raise ValueError(f"[{name}] Please set at least one of '{name}.{param}' or '{name}.{param_per_gpu}'.")

        if mbs is not None and mbs_per_gpu is not None:
            raise ValueError(
                f"[{name}] You have set both '{name}.{param}' AND '{name}.{param_per_gpu}'. Please remove "
                f"'{name}.{param}' because only '*_{param_per_gpu}' is supported (the former is deprecated)."
            )


@dataclass
class McoreActorConfig(ActorConfig):
    """Configuration for Megatron actor models.

    The inheritance from BaseConfig provides omegaconf.DictConfig-like interface for a dataclass config.

    Args:
        strategy (str): Training strategy set to 'megatron' for Megatron parallelism.
        load_weight (bool): Whether to load model weights from checkpoint.
        megatron (dict[str, Any]): Configuration for Megatron parallelism settings.
        profile (dict[str, Any]): Configuration for profiling settings.
    """

    strategy: str = "megatron"
    load_weight: bool = True
    megatron: McoreEngineConfig = field(default_factory=McoreEngineConfig)
    profile: dict[str, Any] = field(default_factory=dict)
    use_rollout_log_probs: bool = False

    def __post_init__(self):
        """Validate FSDP actor configuration parameters."""
        super().__post_init__()
        self.engine = self.megatron


@dataclass
class FSDPActorConfig(ActorConfig):
    """Configuration for FSDP actor models.

    The inheritance from BaseConfig provides omegaconf.DictConfig-like interface for a dataclass config.

    Args:
        strategy (str): Training strategy set to 'fsdp' for Fully Sharded Data Parallel.
        grad_clip (float): Gradient clipping threshold.
        ulysses_sequence_parallel_size (int): [DEPRECATED] Ulysses sequence parallel size for long sequences.
        entropy_from_logits_with_chunking (bool): Whether to compute entropy from logits
            with chunking for memory efficiency.
        entropy_checkpointing (bool): Whether to use gradient checkpointing for entropy computation.
        fsdp_config (dict[str, Any]): Configuration for FSDP settings.
        use_remove_padding (bool): Whether to remove padding tokens in inputs during training
    """

    strategy: str = "fsdp"
    grad_clip: float = 1.0
    ulysses_sequence_parallel_size: int = 1
    entropy_from_logits_with_chunking: bool = False
    entropy_checkpointing: bool = False
    fsdp_config: FSDPEngineConfig = field(default_factory=FSDPEngineConfig)
    use_remove_padding: bool = False
    use_rollout_log_probs: bool = False

    def __post_init__(self):
        """Validate FSDP actor configuration parameters."""
        super().__post_init__()
        self.engine = self.fsdp_config

        # backward compatibility
        if self.ulysses_sequence_parallel_size > 1:
            self.fsdp_config.ulysses_sequence_parallel_size = self.ulysses_sequence_parallel_size

    def validate(self, n_gpus: int, train_batch_size: int, model_config: dict = None):
        """Validate FSDP actor configuration with runtime parameters."""
        super().validate(n_gpus, train_batch_size, model_config)

        if self.strategy in {"fsdp", "fsdp2"} and self.ulysses_sequence_parallel_size > 1:
            if model_config and not model_config.get("use_remove_padding", False):
                raise ValueError(
                    "When using sequence parallelism for actor/ref policy, you must enable `use_remove_padding`."
                )
