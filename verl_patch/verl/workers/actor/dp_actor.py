# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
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
"""
Single Process Actor
"""

import json
import logging
import os
import random
import sys
import threading
import time
import zlib
from contextlib import nullcontext
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.tensor import DTensor, Replicate

import verl.utils.torch_functional as verl_F
from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss, get_policy_loss_fn, kl_penalty
from verl.trainer.ppo.gradient_mcpo import (
    GradientMCPOBank,
    GradientMCPORecord,
    SemanticGradientTokens,
    SparseReadoutRows,
    SparseReadoutTokens,
    aggregate_segment_sketches,
    aggregate_semantic_segments,
    aggregate_sparse_readout,
    build_reasoning_segments,
    compute_normed_hidden,
    grpo_active_coefficients,
    joint_gradient_hypersphere_rank,
    multi_positive_contrastive_loss,
    polarity_gradient_metrics,
    prefill_response_indices,
    segment_interaction_scores,
    semantic_pre_readout_gradient_unit,
    semantic_transfer_and_similarity,
    shuffle_selected_polarities,
    signed_top_fraction_masks,
    sparse_output_residuals,
    sparse_readout_dot,
    split_readout_masks,
    tensor_sketch_output_gradient_tokens,
    token_pair_attributions,
)
from verl.utils import as_torch_index
from verl.utils.attention_utils import index_first_axis, pad_input, rearrange, unpad_input
from verl.utils.device import get_device_id, get_device_name
from verl.utils.fsdp_utils import FSDPModule, fsdp2_clip_grad_norm_
from verl.utils.profiler import GPUMemoryLogger
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import prepare_dynamic_batch, restore_dynamic_batch
from verl.utils.torch_dtypes import PrecisionType
from verl.utils.torch_functional import logprobs_from_logits
from verl.utils.ulysses import gather_outputs_and_unpad, ulysses_pad, ulysses_pad_and_slice_inputs
from verl.workers.actor import BasePPOActor
from verl.workers.config import ActorConfig

__all__ = ["DataParallelPPOActor"]

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def _set_grad_tensors(params: list[torch.nn.Parameter], grad_tensors: list[torch.Tensor]) -> None:
    """Assign resolved gradient tensors back to parameters."""
    for p, g in zip(params, grad_tensors):
        if p.grad is None:
            p.grad = g.clone()
        else:
            p.grad.copy_(g)


class LayerWisePCGradUtility:
    """Layer-wise PCGrad for task-conditioned gradient surgery."""

    def __init__(self, model: nn.Module):
        self.named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        self.params = [p for _, p in self.named_params]

    def apply_projection(self, task_grad_buffers: dict[str, list[torch.Tensor]]) -> tuple[list[torch.Tensor], dict[str, float]]:
        task_names = list(task_grad_buffers.keys())
        num_tasks = len(task_names)
        if num_tasks <= 1:
            final_grads: list[torch.Tensor] = []
            for i in range(len(self.params)):
                g_sum = torch.zeros_like(self.params[i])
                for t in task_names:
                    g_sum.add_(task_grad_buffers[t][i])
                final_grads.append(g_sum)
            return final_grads, {}

        final_grads: list[torch.Tensor] = []
        metrics: dict[str, float] = {}
        sorted_task_names = sorted(task_names)
        for p_idx, (param_name, param) in enumerate(self.named_params):
            original_grads: dict[str, torch.Tensor] = {}
            for t in task_names:
                g = task_grad_buffers[t][p_idx]
                original_grads[t] = g.detach().clone() if g is not None else torch.zeros_like(param)

            cos_sum = 0.0
            cos_cnt = 0
            for i in range(len(sorted_task_names)):
                for j in range(i + 1, len(sorted_task_names)):
                    t1 = sorted_task_names[i]
                    t2 = sorted_task_names[j]
                    g1 = original_grads[t1]
                    g2 = original_grads[t2]
                    dot_product = torch.sum(g1 * g2)
                    norm_1 = torch.norm(g1)
                    norm_2 = torch.norm(g2)
                    if norm_1 > 1e-8 and norm_2 > 1e-8:
                        cosine = dot_product / (norm_1 * norm_2)
                        cos_sum += float(cosine.item())
                    cos_cnt += 1
            # Use fixed metric keys across workers to avoid missing-key reduction failures.
            metrics[f"actor/mgs_layer_cos_mean/{param_name}"] = (cos_sum / cos_cnt) if cos_cnt > 0 else 0.0

            projected_grads = {t: original_grads[t].clone() for t in task_names}
            task_indices = torch.randperm(num_tasks).tolist()
            conflict_count = 0
            for i in task_indices:
                task_i = task_names[i]
                g_i = projected_grads[task_i]
                other_tasks = [x for x in task_indices if x != i]
                random.shuffle(other_tasks)
                for j in other_tasks:
                    task_j = task_names[j]
                    g_j_original = original_grads[task_j]
                    dot_product = torch.sum(g_i * g_j_original)
                    if dot_product < 0:
                        conflict_count += 1
                        norm_sq_j = torch.sum(g_j_original * g_j_original)
                        if norm_sq_j > 1e-12:
                            g_i.sub_((dot_product / norm_sq_j) * g_j_original)

            metrics[f"actor/mgs_layer_conflict_cnt/{param_name}"] = float(conflict_count)
            g_sum = torch.zeros_like(param)
            for t in task_names:
                g_sum.add_(projected_grads[t])
            final_grads.append(g_sum)
        return final_grads, metrics


class DataParallelPPOActor(BasePPOActor):
    """FSDP DataParallel PPO Actor or Ref worker

    Args:
        config (ActorConfig): Actor config
        actor_module (nn.Module): Actor or ref module
        actor_optimizer (torch.optim.Optimizer, optional): Actor optimizer. Defaults to None.
    """

    def __init__(
        self,
        config: ActorConfig,
        actor_module: nn.Module,
        actor_optimizer: torch.optim.Optimizer = None,
        tokenizer=None,
    ):
        """When optimizer is None, it is Reference Policy"""
        super().__init__(config)
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer
        self.tokenizer = tokenizer
        role = "Ref" if actor_optimizer is None else "Actor"

        self.use_remove_padding = self.config.get("use_remove_padding", False)
        if torch.distributed.get_rank() == 0:
            print(f"{role} use_remove_padding={self.use_remove_padding}")
        self.use_fused_kernels = self.config.get("use_fused_kernels", False)
        if torch.distributed.get_rank() == 0:
            print(f"{role} use_fused_kernels={self.use_fused_kernels}")

        self.ulysses_sequence_parallel_size = self.config.ulysses_sequence_parallel_size
        self.use_ulysses_sp = self.ulysses_sequence_parallel_size > 1

        if self.config.entropy_from_logits_with_chunking:
            entropy_from_logits = verl_F.entropy_from_logits_with_chunking
        else:
            entropy_from_logits = verl_F.entropy_from_logits

        self.compute_entropy_from_logits = (
            torch.compile(entropy_from_logits, dynamic=True)
            if self.config.get("use_torch_compile", True)  # use torch compile by default
            else entropy_from_logits
        )
        self.device_name = get_device_name()
        self.param_dtype = PrecisionType.to_dtype(self.config.fsdp_config.get("dtype", "bfloat16"))
        if self.param_dtype == torch.float16:
            from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler

            self.scaler = ShardedGradScaler(growth_interval=400)
        else:
            self.scaler = None

        # Optional meta-related configs.
        # - meta_*: original prototype/source regularization path (kept for feature/stat extraction)
        # - outer_*: batch-level outer-loop reweighting path for pg_loss scaling
        # Actor config has `policy_loss`, while ref config may not.
        # Ref worker never uses update path, so default to empty config there.
        if hasattr(self.config, "get"):
            policy_loss_cfg = self.config.get("policy_loss", {})
        else:
            policy_loss_cfg = getattr(self.config, "policy_loss", {})

        self.meta_enable = bool(policy_loss_cfg.get("meta_enable", False))
        self.meta_beta = float(policy_loss_cfg.get("meta_beta", 0.0))
        self.meta_support_ratio = float(policy_loss_cfg.get("meta_support_ratio", 0.6))
        self.meta_temperature = float(policy_loss_cfg.get("meta_temperature", 0.2))
        self.meta_source_coef = float(policy_loss_cfg.get("meta_source_coef", 1.0))
        self.meta_proto_coef = float(policy_loss_cfg.get("meta_proto_coef", 1.0))
        self.meta_proto_momentum = float(policy_loss_cfg.get("meta_proto_momentum", 0.9))
        self.meta_max_tokens = int(policy_loss_cfg.get("meta_max_tokens", 256))
        self.meta_repr_type = str(policy_loss_cfg.get("meta_repr_type", "embedding")).lower()
        self.meta_repr_allow_fallback = bool(policy_loss_cfg.get("meta_repr_allow_fallback", True))
        # Hook DTensor handling:
        # - False(default): keep local shard to avoid accidental all-gather shape expansion.
        # - True: force replicate before to_local (legacy behavior).
        self.meta_repr_dtensor_replicate = bool(policy_loss_cfg.get("meta_repr_dtensor_replicate", False))
        # Optional fallback switch; off by default to preserve embedding/last_layer workflows.
        self.meta_auto_fallback_to_log_prob = bool(policy_loss_cfg.get("meta_auto_fallback_to_log_prob", False))
        self.meta_scope = str(policy_loss_cfg.get("meta_scope", "micro_batch")).lower()
        # Outer-loop reweighting for pg_loss.
        self.outer_enable = bool(policy_loss_cfg.get("outer_enable", False))
        self.outer_mode = str(policy_loss_cfg.get("outer_mode", "ema")).lower()
        self.outer_use_meta_stats = bool(policy_loss_cfg.get("outer_use_meta_stats", True))
        self.outer_source_coef = float(policy_loss_cfg.get("outer_source_coef", 1.0))
        self.outer_proto_coef = float(policy_loss_cfg.get("outer_proto_coef", 1.0))
        self.outer_zero_coef = float(policy_loss_cfg.get("outer_zero_coef", 1.0))
        self.outer_forget_coef = float(policy_loss_cfg.get("outer_forget_coef", 1.0))
        self.outer_zero_adv_threshold = float(policy_loss_cfg.get("outer_zero_adv_threshold", 1e-6))
        self.outer_temperature = float(policy_loss_cfg.get("outer_temperature", 1.0))
        self.outer_ema = float(policy_loss_cfg.get("outer_ema", 0.9))
        self.outer_weight_min = float(policy_loss_cfg.get("outer_weight_min", 0.5))
        self.outer_weight_max = float(policy_loss_cfg.get("outer_weight_max", 2.0))
        # Meta-gradient controller configs (effective when outer_mode == "meta_gradient").
        self.outer_controller_lr = float(policy_loss_cfg.get("outer_controller_lr", 1e-4))
        self.outer_controller_hidden_dim = int(policy_loss_cfg.get("outer_controller_hidden_dim", 64))
        self.outer_source_embed_dim = int(policy_loss_cfg.get("outer_source_embed_dim", 16))
        self.outer_max_sources = max(1, int(policy_loss_cfg.get("outer_max_sources", 4096)))
        self.outer_weight_uniform_mix = float(policy_loss_cfg.get("outer_weight_uniform_mix", 0.05))
        self.outer_meta_query_ratio = float(policy_loss_cfg.get("outer_meta_query_ratio", 0.4))
        self.outer_meta_hard_coef = float(policy_loss_cfg.get("outer_meta_hard_coef", 1.0))
        self.outer_meta_pc_coef = float(policy_loss_cfg.get("outer_meta_pc_coef", 0.5))
        self.outer_meta_sd_coef = float(policy_loss_cfg.get("outer_meta_sd_coef", 0.5))
        self.outer_meta_entropy_coef = float(policy_loss_cfg.get("outer_meta_entropy_coef", 0.01))
        self.outer_meta_loss_coef = float(policy_loss_cfg.get("outer_meta_loss_coef", 1.0))
        # MCPO module: explicit ConML inner/outer adaptation path
        self.mcpo_enable = bool(policy_loss_cfg.get("mcpo_enable", False))
        self.mcpo_repr_type = str(policy_loss_cfg.get("mcpo_repr_type", "log_prob")).lower()
        self.mcpo_support_ratio = float(policy_loss_cfg.get("mcpo_support_ratio", 0.6))
        self.mcpo_resample_query = bool(policy_loss_cfg.get("mcpo_resample_query", True))
        self.mcpo_inner_lr = policy_loss_cfg.get("mcpo_inner_lr", None)
        if self.mcpo_inner_lr is not None:
            self.mcpo_inner_lr = float(self.mcpo_inner_lr)
        self.mcpo_meta_beta = float(policy_loss_cfg.get("mcpo_meta_beta", 0.1))
        self.mcpo_in_coef = float(policy_loss_cfg.get("mcpo_in_coef", 1.0))
        self.mcpo_out_coef = float(policy_loss_cfg.get("mcpo_out_coef", 1.0))
        self.mcpo_outer_grad_repr_type = self.mcpo_repr_type
        # Flow-MCPO: prompt/source-aware calibration with learnable Z_phi(x,s).
        self.flow_mcpo_enable = bool(policy_loss_cfg.get("flow_mcpo_enable", False))
        self.flow_mcpo_repr_type = str(policy_loss_cfg.get("flow_mcpo_repr_type", "last_layer")).lower()
        self.flow_mcpo_max_tokens = int(policy_loss_cfg.get("flow_mcpo_max_tokens", self.meta_max_tokens))
        self.flow_mcpo_z_loss_coef = float(policy_loss_cfg.get("flow_mcpo_z_loss_coef", 1.0))
        self.flow_mcpo_z_huber_delta = float(policy_loss_cfg.get("flow_mcpo_z_huber_delta", 1.0))
        self.flow_mcpo_log_z_micro_batch_size = max(1, int(policy_loss_cfg.get("flow_mcpo_log_z_micro_batch_size", 64)))
        # Causal-MCPO: additive auxiliary supervision from causal confidence.
        self.causal_mcpo_aux_enable = bool(policy_loss_cfg.get("causal_mcpo_aux_enable", False))
        self.causal_mcpo_aux_coef = float(policy_loss_cfg.get("causal_mcpo_aux_coef", 0.1))
        self.causal_mcpo_aux_loss_type = str(policy_loss_cfg.get("causal_mcpo_aux_loss_type", "bce")).lower()
        # Atomic MCPO is deliberately separate from the legacy mcpo_enable meta-learning path.
        self.atomic_mcpo_enable = bool(policy_loss_cfg.get("atomic_mcpo_enable", False))
        self.atomic_mcpo_coef = float(policy_loss_cfg.get("atomic_mcpo_coef", 0.1))
        self.atomic_mcpo_v18_compat = bool(
            policy_loss_cfg.get("atomic_mcpo_v18_compat", False)
        )
        self.atomic_mcpo_same_scope_weight = max(
            0.0, float(policy_loss_cfg.get("atomic_mcpo_same_scope_weight", 0.25))
        )
        self.atomic_mcpo_cross_scope_weight = max(
            0.0, float(policy_loss_cfg.get("atomic_mcpo_cross_scope_weight", 1.0))
        )
        self.atomic_mcpo_unpaired_positive_weight = max(
            0.0,
            float(
                policy_loss_cfg.get(
                    "atomic_mcpo_unpaired_positive_weight",
                    policy_loss_cfg.get("atomic_mcpo_unpaired_cross_positive_weight", 0.2),
                )
            ),
        )
        self.atomic_mcpo_unpaired_negative_weight = max(
            0.0, float(policy_loss_cfg.get("atomic_mcpo_unpaired_negative_weight", 0.1))
        )
        self.atomic_mcpo_unpaired_negative_margin = max(
            0.0, float(policy_loss_cfg.get("atomic_mcpo_unpaired_negative_margin", 0.02))
        )
        self.atomic_mcpo_unpaired_cross_positive_weight = max(
            0.0, float(policy_loss_cfg.get("atomic_mcpo_unpaired_cross_positive_weight", 0.2))
        )
        self.atomic_mcpo_topk = max(1, int(policy_loss_cfg.get("atomic_mcpo_topk", 16)))
        self.atomic_mcpo_temperature = max(float(policy_loss_cfg.get("atomic_mcpo_temperature", 0.05)), 1e-6)
        self.atomic_mcpo_smoothing = max(float(policy_loss_cfg.get("atomic_mcpo_smoothing", 1e-6)), 1e-12)
        actor_root = getattr(self.actor_module, "module", self.actor_module)
        self.atomic_mcpo_vocab_size = max(int(getattr(actor_root.config, "vocab_size", 1)), 1)
        if self.atomic_mcpo_enable and self.use_fused_kernels:
            raise ValueError("atomic MCPO requires actor logits; set actor.use_fused_kernels=False")
        # Final MCPO: entropy-defined reasoning segments and signed segment-gradient relations.
        # This branch is standalone from legacy hidden-state, teacher-distribution, and KL variants.
        self.gradient_mcpo_enable = bool(policy_loss_cfg.get("gradient_mcpo_enable", False))
        self.gradient_mcpo_coef = max(0.0, float(policy_loss_cfg.get("gradient_mcpo_coef", 0.05)))
        self.gradient_mcpo_cross_weight = max(0.0, float(policy_loss_cfg.get("gradient_mcpo_cross_weight", 1.0)))
        self.gradient_mcpo_in_weight = max(0.0, float(policy_loss_cfg.get("gradient_mcpo_in_weight", 0.25)))
        self.gradient_mcpo_temperature = max(float(policy_loss_cfg.get("gradient_mcpo_temperature", 0.10)), 1e-6)
        self.gradient_mcpo_score_mode = str(
            policy_loss_cfg.get("gradient_mcpo_score_mode", "cosine")
        ).lower()
        self.gradient_mcpo_segment_mode = str(policy_loss_cfg.get("gradient_mcpo_segment_mode", "entropy")).lower()
        self.gradient_mcpo_entropy_source = policy_loss_cfg.get("gradient_mcpo_entropy_source", "actor")
        if self.gradient_mcpo_entropy_source not in {"actor", "old_policy"}:
            raise ValueError("gradient_mcpo_entropy_source must be 'actor' or 'old_policy'")
        self.gradient_mcpo_threshold_mode = str(
            policy_loss_cfg.get("gradient_mcpo_threshold_mode", "quantile")
        ).lower()
        self.gradient_mcpo_entropy_threshold = float(
            policy_loss_cfg.get("gradient_mcpo_entropy_threshold", 0.80)
        )
        self.gradient_mcpo_max_segments = max(1, int(policy_loss_cfg.get("gradient_mcpo_max_segments", 8)))
        self.gradient_mcpo_min_segment_tokens = max(
            1, int(policy_loss_cfg.get("gradient_mcpo_min_segment_tokens", 8))
        )
        self.gradient_mcpo_sketch_dim = max(8, int(policy_loss_cfg.get("gradient_mcpo_sketch_dim", 256)))
        self.gradient_mcpo_sketch_seed = int(policy_loss_cfg.get("gradient_mcpo_sketch_seed", 17))
        self.gradient_mcpo_interaction = policy_loss_cfg.get("gradient_mcpo_interaction", "sgs")
        if self.gradient_mcpo_interaction not in {"sgs", "exact_readout", "semantic_gradient"}:
            raise ValueError("gradient_mcpo_interaction must be 'sgs', 'exact_readout', or 'semantic_gradient'")
        self.gradient_mcpo_positive_only = bool(
            policy_loss_cfg.get(
                "gradient_mcpo_positive_only",
                self.gradient_mcpo_interaction == "semantic_gradient",
            )
        )
        self.gradient_mcpo_group_size = max(1, int(policy_loss_cfg.get("gradient_mcpo_group_size", 8)))
        self.gradient_mcpo_residual_topk = max(1, int(policy_loss_cfg.get("gradient_mcpo_residual_topk", 32)))
        self.gradient_mcpo_bank_capacity_per_domain = max(
            1, int(policy_loss_cfg.get("gradient_mcpo_bank_capacity_per_domain", 32))
        )
        self.gradient_mcpo_max_policy_age = max(0, int(policy_loss_cfg.get("gradient_mcpo_max_policy_age", 8)))
        self.gradient_mcpo_candidates_per_scope = max(
            1, int(policy_loss_cfg.get("gradient_mcpo_candidates_per_scope", 16))
        )
        self.gradient_mcpo_prefill_responses = int(policy_loss_cfg.get("gradient_mcpo_prefill_responses", 0))
        if self.gradient_mcpo_prefill_responses < 0:
            raise ValueError("gradient_mcpo_prefill_responses must be nonnegative")
        if self.gradient_mcpo_prefill_responses and self.gradient_mcpo_interaction == "sgs":
            raise ValueError("MCPO bank prefill requires exact_readout or semantic_gradient")
        if (
            self.gradient_mcpo_prefill_responses
            and self.gradient_mcpo_interaction == "exact_readout"
            and self.gradient_mcpo_max_policy_age != 0
        ):
            raise ValueError("MCPO bank prefill for exact_readout requires gradient_mcpo_max_policy_age=0")
        self.gradient_mcpo_relation_keep_ratio = float(
            policy_loss_cfg.get("gradient_mcpo_relation_keep_ratio", 0.20)
        )
        if not 0.0 < self.gradient_mcpo_relation_keep_ratio <= 1.0:
            raise ValueError(
                "gradient_mcpo_relation_keep_ratio must lie in (0, 1], "
                f"got {self.gradient_mcpo_relation_keep_ratio}"
            )
        self.gradient_mcpo_usage = str(
            policy_loss_cfg.get("gradient_mcpo_usage", "contrastive")
        ).lower()
        if self.gradient_mcpo_usage not in {"contrastive", "gate"}:
            raise ValueError(
                "gradient_mcpo_usage must be 'contrastive' or 'gate', "
                f"got {self.gradient_mcpo_usage}"
            )
        self.gradient_mcpo_gate_beta = float(policy_loss_cfg.get("gradient_mcpo_gate_beta", 0.25))
        self.gradient_mcpo_polarity_mode = str(
            policy_loss_cfg.get("gradient_mcpo_polarity_mode", "signed")
        ).lower()
        self.gradient_mcpo_logit_scaling = str(policy_loss_cfg.get("gradient_mcpo_logit_scaling", "none")).lower()
        if self.gradient_mcpo_logit_scaling not in {"none", "anchor_mean_abs", "fixed"}:
            raise ValueError("gradient_mcpo_logit_scaling must be 'none', 'anchor_mean_abs' or 'fixed'")
        self.gradient_mcpo_pair_mining = policy_loss_cfg.get("gradient_mcpo_pair_mining", "signed_top")
        self.gradient_mcpo_shuffle_mode = policy_loss_cfg.get("gradient_mcpo_shuffle_mode", "legacy")
        if self.gradient_mcpo_shuffle_mode not in {"legacy", "uniform_selected"}:
            raise ValueError("gradient_mcpo_shuffle_mode must be 'legacy' or 'uniform_selected'")
        self.gradient_mcpo_fixed_logit_scale = float(policy_loss_cfg.get("gradient_mcpo_fixed_logit_scale", 5e-8))
        self.gradient_mcpo_min_reference_strength = float(
            policy_loss_cfg.get("gradient_mcpo_min_reference_strength", 0.05)
        )
        self.gradient_mcpo_pairs_per_polarity = int(policy_loss_cfg.get("gradient_mcpo_pairs_per_polarity", 4))
        if self.gradient_mcpo_pair_mining not in {"signed_top", "split_readout"}:
            raise ValueError("gradient_mcpo_pair_mining must be 'signed_top' or 'split_readout'")
        if self.gradient_mcpo_pair_mining == "split_readout" or self.gradient_mcpo_logit_scaling == "fixed":
            if not np.isfinite(self.gradient_mcpo_fixed_logit_scale) or self.gradient_mcpo_fixed_logit_scale < 1e-12:
                raise ValueError("gradient_mcpo_fixed_logit_scale must be finite and at least 1e-12")
        if self.gradient_mcpo_pair_mining == "split_readout":
            if (
                self.gradient_mcpo_interaction != "exact_readout"
                or self.gradient_mcpo_score_mode != "raw"
                or self.gradient_mcpo_usage != "contrastive"
                or self.gradient_mcpo_logit_scaling != "none"
            ):
                raise ValueError("split_readout requires raw exact_readout, contrastive usage and no adaptive scaling")
            if not 0 <= self.gradient_mcpo_min_reference_strength < float("inf"):
                raise ValueError("gradient_mcpo_min_reference_strength must be nonnegative and finite")
            if self.gradient_mcpo_pairs_per_polarity < 1:
                raise ValueError("gradient_mcpo_pairs_per_polarity must be positive")
        self.gradient_mcpo_profile = bool(policy_loss_cfg.get("gradient_mcpo_profile", False))
        self.gradient_mcpo_probe_interval = max(0, int(policy_loss_cfg.get("gradient_mcpo_probe_interval", 0)))
        self._gradient_mcpo_last_probe_step = -1
        self._gradient_mcpo_probe_hidden = None
        self.gradient_mcpo_case_logging = bool(policy_loss_cfg.get("gradient_mcpo_case_logging", False))
        self.gradient_mcpo_case_log_interval = max(
            1, int(policy_loss_cfg.get("gradient_mcpo_case_log_interval", 25))
        )
        self.gradient_mcpo_case_examples_per_bucket = max(
            1, int(policy_loss_cfg.get("gradient_mcpo_case_examples_per_bucket", 2))
        )
        self.gradient_mcpo_case_context_tokens = max(
            0, int(policy_loss_cfg.get("gradient_mcpo_case_context_tokens", 64))
        )
        self.gradient_mcpo_case_max_chars = max(
            256, int(policy_loss_cfg.get("gradient_mcpo_case_max_chars", 2000))
        )
        # Opt-in token-level case probe. CPU storage is bounded per step and
        # never participates in the loss or the gradient update.
        self.gradient_mcpo_token_case_logging = bool(
            policy_loss_cfg.get("gradient_mcpo_token_case_logging", False)
        )
        self.gradient_mcpo_token_case_max_records_per_step = max(
            1, int(policy_loss_cfg.get("gradient_mcpo_token_case_max_records_per_step", 64))
        )
        self.gradient_mcpo_token_case_max_segment_tokens = max(
            1, int(policy_loss_cfg.get("gradient_mcpo_token_case_max_segment_tokens", 96))
        )
        self.gradient_mcpo_token_case_max_tokens_per_record = max(
            1, int(policy_loss_cfg.get("gradient_mcpo_token_case_max_tokens_per_record", 256))
        )
        self._gradient_mcpo_token_case_record_step = -1
        self._gradient_mcpo_token_case_record_count = 0
        if self.gradient_mcpo_score_mode not in {"cosine", "raw"}:
            raise ValueError(f"unsupported gradient_mcpo_score_mode={self.gradient_mcpo_score_mode}")
        if self.gradient_mcpo_polarity_mode not in {"signed", "shuffled"}:
            raise ValueError(f"unsupported gradient_mcpo_polarity_mode={self.gradient_mcpo_polarity_mode}")
        if self.gradient_mcpo_segment_mode not in {"entropy", "nll", "fixed", "random", "response"}:
            raise ValueError(f"unsupported gradient_mcpo_segment_mode={self.gradient_mcpo_segment_mode}")
        if self.gradient_mcpo_threshold_mode not in {"quantile", "absolute"}:
            raise ValueError(f"unsupported gradient_mcpo_threshold_mode={self.gradient_mcpo_threshold_mode}")
        if self.gradient_mcpo_enable and self.use_fused_kernels:
            raise ValueError("gradient MCPO requires actor logits; set actor.use_fused_kernels=False")
        if self.gradient_mcpo_enable and self.use_ulysses_sp:
            raise ValueError(
                "gradient MCPO currently requires ulysses_sequence_parallel_size=1 so segment sketches "
                "remain local without a vocabulary all-gather"
            )
        if self.gradient_mcpo_enable and (
            self.atomic_mcpo_enable or bool(policy_loss_cfg.get("mdc_mcpo_cl_enable", False))
        ):
            raise ValueError(
                f"gradient MCPO is standalone; atomic={self.atomic_mcpo_enable!r} "
                f"raw_atomic={policy_loss_cfg.get('atomic_mcpo_enable', None)!r} "
                f"raw_mdc={policy_loss_cfg.get('mdc_mcpo_cl_enable', None)!r}"
            )
        self._gradient_mcpo_bank = GradientMCPOBank(
            capacity_per_domain=self.gradient_mcpo_bank_capacity_per_domain,
            max_age=self.gradient_mcpo_max_policy_age,
            candidates_per_scope=self.gradient_mcpo_candidates_per_scope,
            max_payload_bytes=(
                int(policy_loss_cfg.get("gradient_mcpo_readout_bank_mib", 512)) * (1024**2)
                if self.gradient_mcpo_interaction == "exact_readout" else None
            ),
        )
        self._gradient_mcpo_update_step = 0
        self._gradient_mcpo_first_update_step = 0
        self._gradient_mcpo_record_counter = 0
        self._gradient_mcpo_case_last_step = -1
        self.mdc_mcpo_cl_enable = bool(policy_loss_cfg.get("mdc_mcpo_cl_enable", False))
        self.mdc_mcpo_cl_coef = float(policy_loss_cfg.get("mdc_mcpo_cl_coef", 0.1))
        self.mdc_mcpo_cl_gamma = float(policy_loss_cfg.get("mdc_mcpo_cl_gamma", 0.5))
        self.mdc_mcpo_cl_temperature = max(float(policy_loss_cfg.get("mdc_mcpo_cl_temperature", 0.1)), 1e-6)
        # Cross-domain positive attraction (soft) + cross-negative separation (explicit).
        self.mdc_mcpo_cross_attr_coef = float(policy_loss_cfg.get("mdc_mcpo_cross_attr_coef", 0.5))
        self.mdc_mcpo_cross_sep_coef = float(policy_loss_cfg.get("mdc_mcpo_cross_sep_coef", 0.1))
        self.mdc_mcpo_proj_dim = int(policy_loss_cfg.get("mdc_mcpo_proj_dim", 256))
        self.mdc_mcpo_proj_hidden_dim = int(policy_loss_cfg.get("mdc_mcpo_proj_hidden_dim", 256))
        self.mdc_mcpo_positive_reward_threshold = float(policy_loss_cfg.get("mdc_mcpo_positive_reward_threshold", 0.0))
        self.mdc_mcpo_cl_scope = str(policy_loss_cfg.get("mdc_mcpo_cl_scope", "micro_batch")).lower()
        if self.mdc_mcpo_cl_scope in {"mini", "batch"}:
            self.mdc_mcpo_cl_scope = "mini_batch"
        if self.mdc_mcpo_cl_scope == "micro":
            self.mdc_mcpo_cl_scope = "micro_batch"
        if self.mdc_mcpo_cl_scope not in {"micro_batch", "mini_batch"}:
            logger.warning("Unknown mdc_mcpo_cl_scope=%s, fallback to 'micro_batch'", self.mdc_mcpo_cl_scope)
            self.mdc_mcpo_cl_scope = "micro_batch"
        self.mdc_mcpo_cl_pool_use_rollout_repr = bool(
            policy_loss_cfg.get("mdc_mcpo_cl_pool_use_rollout_repr", False)
        )
        # CRC: one structured CL backward per PPO mini-batch (concat micro hiddens); requires mini_batch scope.
        self.crc_cl_end_minibatch = bool(policy_loss_cfg.get("crc_cl_end_minibatch", False))
        if self.crc_cl_end_minibatch and self.mdc_mcpo_cl_scope != "mini_batch":
            logger.warning(
                "crc_cl_end_minibatch=True requires mdc_mcpo_cl_scope=mini_batch; disabling CRC end-of-minibatch CL."
            )
            self.crc_cl_end_minibatch = False
        self.mdc_mcpo_cl_warmup_batches = max(0, int(policy_loss_cfg.get("mdc_mcpo_cl_warmup_batches", 0)))
        self._mdc_cl_warmup_optimizer_steps_done = 0
        self.mgs_enable = bool(policy_loss_cfg.get("mgs_enable", False))
        self.mgs_task_key = str(policy_loss_cfg.get("mgs_task_key", "ability")).lower()
        self.outer_meta_scope = str(policy_loss_cfg.get("outer_meta_scope", "mini_batch")).lower()
        # ConML-guided outer objective coefficients. Fallback to old names for compatibility.
        self.outer_conml_rl_coef = float(policy_loss_cfg.get("outer_conml_rl_coef", self.outer_meta_hard_coef))
        self.outer_conml_in_coef = float(policy_loss_cfg.get("outer_conml_in_coef", self.outer_meta_pc_coef))
        self.outer_conml_out_coef = float(policy_loss_cfg.get("outer_conml_out_coef", self.outer_meta_sd_coef))
        self.outer_conml_bal_coef = float(policy_loss_cfg.get("outer_conml_bal_coef", 0.2))
        self.outer_conml_entropy_coef = float(
            policy_loss_cfg.get("outer_conml_entropy_coef", self.outer_meta_entropy_coef)
        )
        if self.meta_repr_type not in {"embedding", "last_layer", "log_prob"}:
            logger.warning(
                "Unknown meta_repr_type=%s, fallback to 'embedding'",
                self.meta_repr_type,
            )
            self.meta_repr_type = "embedding"
        if self.mcpo_repr_type not in {"embedding", "last_layer", "log_prob"}:
            logger.warning(
                "Unknown mcpo_repr_type=%s, fallback to 'log_prob'",
                self.mcpo_repr_type,
            )
            self.mcpo_repr_type = "log_prob"
            self.mcpo_outer_grad_repr_type = "log_prob"
        if self.flow_mcpo_repr_type not in {"embedding", "last_layer", "log_prob"}:
            logger.warning(
                "Unknown flow_mcpo_repr_type=%s, fallback to 'last_layer'",
                self.flow_mcpo_repr_type,
            )
            self.flow_mcpo_repr_type = "last_layer"
        if self.causal_mcpo_aux_loss_type not in {"bce", "mse"}:
            logger.warning(
                "Unknown causal_mcpo_aux_loss_type=%s, fallback to 'bce'",
                self.causal_mcpo_aux_loss_type,
            )
            self.causal_mcpo_aux_loss_type = "bce"
        if self.flow_mcpo_enable and self.flow_mcpo_repr_type == "log_prob" and not self.meta_enable:
            # Reuse the shared log-prob representation path with Flow-MCPO's truncation budget.
            self.meta_max_tokens = self.flow_mcpo_max_tokens
        if self.outer_meta_scope in {"mini", "batch"}:
            self.outer_meta_scope = "mini_batch"
        if self.outer_meta_scope == "micro":
            self.outer_meta_scope = "micro_batch"
        if self.outer_meta_scope not in {"micro_batch", "mini_batch"}:
            logger.warning(
                "Unknown outer_meta_scope=%s, fallback to 'mini_batch'",
                self.outer_meta_scope,
            )
            self.outer_meta_scope = "mini_batch"
        if self.mgs_task_key not in {"ability", "data_source", "source_id"}:
            logger.warning("Unknown mgs_task_key=%s, fallback to 'ability'", self.mgs_task_key)
            self.mgs_task_key = "ability"
        if self.crc_cl_end_minibatch and self.mgs_enable:
            logger.warning("mgs_enable=True is incompatible with crc_cl_end_minibatch=True; disabling MGS for safety.")
            self.mgs_enable = False

        if self.mcpo_enable and isinstance(self.actor_module, FSDP) and self.mcpo_repr_type in {"embedding", "last_layer"}:
            logger.warning(
                "mcpo_repr_type=%s under FSDP is unstable for outer contrastive backward; "
                "using log_prob repr for MCPO outer contrastive gradients while keeping detached metrics unchanged",
                self.mcpo_repr_type,
            )
            self.mcpo_outer_grad_repr_type = "log_prob"

        # FSDP summon_full_params is not thread-safe/re-entrant. Ray actor methods may run in
        # a threadpool, so guard summon_full_params + forward to avoid exit-time assertions.
        self._meta_fsdp_summon_lock: threading.Lock | None = None
        if (
            self.meta_enable
            or self.mcpo_enable
            or (self.outer_enable and self.outer_use_meta_stats)
            or self.flow_mcpo_enable
            or self.mdc_mcpo_cl_enable
            or self.crc_cl_end_minibatch
        ) and isinstance(self.actor_module, FSDP):
            self._meta_fsdp_summon_lock = threading.Lock()
        if self.meta_scope in {"mini", "batch"}:
            self.meta_scope = "mini_batch"
        if self.meta_scope not in {"micro_batch", "mini_batch"}:
            logger.warning(
                "Unknown meta_scope=%s, fallback to 'micro_batch'",
                self.meta_scope,
            )
            self.meta_scope = "micro_batch"

        if (
            self.meta_enable
            and self.meta_scope == "mini_batch"
            and isinstance(self.actor_module, FSDP)
            and self.meta_repr_type in {"embedding", "last_layer"}
        ):
            logger.warning(
                "meta_repr_type=%s with meta_scope=mini_batch under FSDP is unstable; "
                "forcing meta_scope=micro_batch to keep repr_type unchanged",
                self.meta_repr_type,
            )
            self.meta_scope = "micro_batch"

        # Optional fallback for high-risk distributed combo.
        if (
            (self.meta_enable or self.mcpo_enable or (self.outer_enable and self.outer_use_meta_stats))
            and isinstance(self.actor_module, FSDP)
            and self.use_remove_padding
            and self.use_ulysses_sp
            and self.meta_repr_type in {"embedding", "last_layer"}
            and self.meta_auto_fallback_to_log_prob
        ):
            logger.warning(
                "meta_repr_type=%s with FSDP+remove_padding+ulysses_sp is unstable; "
                "forcing meta_repr_type=log_prob due to meta_auto_fallback_to_log_prob=True.",
                self.meta_repr_type,
            )
            self.meta_repr_type = "log_prob"

        # string data_source -> integer source_id map (local to this actor worker)
        self._meta_source_to_id: dict[str, int] = {}
        self._meta_next_source_id = 0
        # source_id -> prototype vector (stored on CPU to keep persistent footprint small)
        self._meta_proto_bank: dict[int, torch.Tensor] = {}

        # Learnable meta-gradient controller for sample-wise pg weighting.
        self.outer_source_embedding: nn.Embedding | None = None
        self.outer_controller: nn.Module | None = None
        self.outer_optimizer: torch.optim.Optimizer | None = None
        if self.outer_enable and self.outer_mode == "meta_gradient" and self.actor_optimizer is not None:
            controller_in_dim = 4 + self.outer_source_embed_dim
            self.outer_source_embedding = nn.Embedding(self.outer_max_sources, self.outer_source_embed_dim)
            self.outer_controller = nn.Sequential(
                nn.Linear(controller_in_dim, self.outer_controller_hidden_dim),
                nn.SiLU(),
                nn.Linear(self.outer_controller_hidden_dim, 1),
            )
            ctrl_device = get_device_id()
            self.outer_source_embedding = self.outer_source_embedding.to(ctrl_device)
            self.outer_controller = self.outer_controller.to(ctrl_device)
            self.outer_optimizer = torch.optim.Adam(
                list(self.outer_source_embedding.parameters()) + list(self.outer_controller.parameters()),
                lr=self.outer_controller_lr,
                betas=(0.9, 0.999),
                weight_decay=0.0,
            )
        elif self.outer_enable and self.outer_mode == "meta_gradient" and self.actor_optimizer is None:
            logger.warning("outer_mode=meta_gradient is enabled on ref policy; controller update is disabled.")
        self.mgs_pcgrad_util: LayerWisePCGradUtility | None = None
        if self.actor_optimizer is not None and self.mgs_enable:
            self.mgs_pcgrad_util = LayerWisePCGradUtility(self.actor_module)

        # running source states for outer reweighting
        self._outer_source_logits: dict[int, float] = {}
        self._outer_source_signal_ema: dict[int, float] = {}
        self._mcpo_active_inner_updates: list[tuple[nn.Parameter, torch.Tensor, float]] | None = None
        # Reuse rollout-stage support adaptation in update_policy_mcpo to avoid duplicated inner backward.
        self._mcpo_cached_rollout_inner_updates: list[tuple[nn.Parameter, torch.Tensor, float]] | None = None
        self._mcpo_cached_rollout_inner_loss: float = 0.0
        self._mcpo_cached_rollout_inner_grad_norm: float = 0.0
        self._mcpo_cached_rollout_support_size: int = 0

    @staticmethod
    def _mcpo_slice_model_inputs_rows(
        model_inputs: dict[str, Any],
        row_idx: torch.Tensor,
        batch_size: int,
    ) -> dict[str, Any]:
        """Select batch rows from tensor/non-tensor model inputs for true support/query sub-batching."""
        if row_idx.dtype != torch.long:
            row_idx = row_idx.to(dtype=torch.long)
        row_idx_cpu = row_idx.detach().cpu().tolist()
        sliced: dict[str, Any] = {}
        for key, value in model_inputs.items():
            if isinstance(value, torch.Tensor):
                if value.dim() > 0 and value.size(0) == batch_size:
                    sliced[key] = value.index_select(0, row_idx.to(device=value.device))
                else:
                    sliced[key] = value
            elif isinstance(value, np.ndarray):
                if value.ndim > 0 and value.shape[0] == batch_size:
                    sliced[key] = value[row_idx_cpu]
                else:
                    sliced[key] = value
            elif isinstance(value, list):
                if len(value) == batch_size:
                    sliced[key] = [value[i] for i in row_idx_cpu]
                else:
                    sliced[key] = value
            elif isinstance(value, tuple):
                if len(value) == batch_size:
                    sliced[key] = tuple(value[i] for i in row_idx_cpu)
                else:
                    sliced[key] = value
            else:
                sliced[key] = value
        return sliced

    @staticmethod
    def _mcpo_apply_inner_adaptation(inner_updates: Sequence[tuple[nn.Parameter, torch.Tensor, float]]) -> None:
        if not inner_updates:
            return
        with torch.no_grad():
            for param, grad, lr in inner_updates:
                param.add_(grad, alpha=-lr)

    def _encode_data_sources(self, raw_sources: torch.Tensor | np.ndarray | Sequence, device: torch.device) -> torch.Tensor:
        """Map data_source strings to stable integer ids on this actor worker."""
        if isinstance(raw_sources, torch.Tensor):
            values = raw_sources.detach().cpu().tolist()
        elif isinstance(raw_sources, np.ndarray):
            values = raw_sources.tolist()
        else:
            values = list(raw_sources)

        ids: list[int] = []
        fixed_ids = {
            "math": 0,
            "code": 1,
            "saferlhf": 2,
            "safety": 2,
            "science": 3,
            "tooluse": 4,
        }
        for v in values:
            key = str(v)
            canonical = key.strip().lower()
            if canonical in fixed_ids:
                ids.append(fixed_ids[canonical])
                continue
            if key not in self._meta_source_to_id:
                self._meta_source_to_id[key] = 1000 + int(zlib.crc32(key.encode("utf-8")))
            ids.append(self._meta_source_to_id[key])
        return torch.as_tensor(ids, device=device, dtype=torch.long)

    def _prepare_meta_micro_batch(self, model_inputs: dict, response_mask: torch.Tensor) -> dict:
        """Build a micro-batch dict for representation extraction and apply optional token truncation."""
        responses = model_inputs["responses"]
        resp_mask = response_mask
        input_ids = model_inputs["input_ids"]
        attention_mask = model_inputs["attention_mask"]
        position_ids = model_inputs["position_ids"]

        if self.meta_max_tokens > 0 and responses.size(1) > self.meta_max_tokens:
            keep_resp = self.meta_max_tokens
            total_resp = responses.size(1)
            prompt_len = input_ids.size(1) - total_resp
            keep_seq = prompt_len + keep_resp
            responses = responses[:, :keep_resp]
            resp_mask = resp_mask[:, :keep_resp]
            input_ids = input_ids[:, :keep_seq]
            attention_mask = attention_mask[:, :keep_seq]
            if position_ids.dim() == 3:
                position_ids = position_ids[..., :keep_seq]
            else:
                position_ids = position_ids[:, :keep_seq]

        micro_batch = {
            "responses": responses,
            "response_mask": resp_mask,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
        }
        if "multi_modal_inputs" in model_inputs:
            micro_batch["multi_modal_inputs"] = model_inputs["multi_modal_inputs"]
        return micro_batch

    def _compute_sequence_repr(self, model_inputs: dict, response_mask: torch.Tensor) -> torch.Tensor:
        """Compute sequence-level representations for meta regularization.

        We intentionally use root actor forward + hooks (instead of summon_full_params +
        direct backbone forward) to avoid FSDP unshard assertions during actor update.

        - embedding: average response token embeddings
        - last_layer: average final hidden states
        """
        micro_batch = self._prepare_meta_micro_batch(model_inputs=model_inputs, response_mask=response_mask)

        try:
            if self.meta_repr_type == "last_layer":
                return self._compute_sequence_repr_via_forward(micro_batch=micro_batch, rep_kind="last_layer")
            return self._compute_sequence_repr_via_forward(micro_batch=micro_batch, rep_kind="embed")
        except Exception as e:
            if self.meta_repr_type == "last_layer" and self.meta_repr_allow_fallback:
                logger.warning("Meta repr last_layer failed (%s); fallback to embedding repr", e)
                return self._compute_sequence_repr_via_forward(micro_batch=micro_batch, rep_kind="embed")
            raise

    def _compute_sequence_repr_via_backbone_hidden_states(self, micro_batch: dict, layer: str) -> torch.Tensor:
        """Compute masked mean-pooled seq repr from backbone hidden_states.

        layer:
          - "embed": use hidden_states[0] (embedding output)
          - "last": use hidden_states[-1] (final hidden state)
        """
        responses = micro_batch["responses"]
        resp_mask = micro_batch["response_mask"]
        response_length = responses.size(1)

        multi_modal_inputs = {}
        if "multi_modal_inputs" in micro_batch:
            from verl.utils.model import extract_multi_modal_inputs

            multi_modal_inputs = extract_multi_modal_inputs(micro_batch["multi_modal_inputs"])

        input_ids = micro_batch["input_ids"]
        attention_mask = micro_batch["attention_mask"]
        position_ids = micro_batch["position_ids"]
        if position_ids.dim() == 3:  # qwen2vl mrope
            position_ids = position_ids.transpose(0, 1)

        # IMPORTANT:
        # If actor is wrapped by FSDP, calling the underlying backbone directly bypasses FSDP
        # param unsharding hooks, and embedding weights may appear as storage size 0.
        # Use summon_full_params to materialize full params for this forward.
        backbone = self._get_backbone_for_hidden_states()
        if isinstance(self.actor_module, FSDP):
            # NOTE:
            # In this environment, `rank0_only` defaults to False already.
            # We keep it explicit and also keep `writeback=True` (default) to avoid
            # potential exit-time assertions in some FSDP versions/configs.
            summon_ctx = FSDP.summon_full_params(
                self.actor_module,
                recurse=True,
                rank0_only=False,
            )
        else:
            from contextlib import nullcontext

            summon_ctx = nullcontext()

        lock_ctx = self._meta_fsdp_summon_lock if (isinstance(self.actor_module, FSDP) and self._meta_fsdp_summon_lock) else None
        if lock_ctx is None:
            from contextlib import nullcontext as _nullcontext

            lock_ctx = _nullcontext()

        with lock_ctx:
            with summon_ctx:
                with torch.autocast(device_type=self.device_name, dtype=self.param_dtype):
                    out = backbone(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        **multi_modal_inputs,
                        use_cache=False,
                        output_hidden_states=True,
                        return_dict=True,
                    )
        hidden = out.hidden_states[0] if layer == "embed" else out.hidden_states[-1]
        if isinstance(hidden, DTensor):
            hidden = hidden.to_local()
            if hasattr(hidden, "wait"):
                hidden = hidden.wait()

        # Use response token span at sequence tail (input_ids = prompt + response)
        hidden_resp = hidden[:, -response_length:, :]
        mask = resp_mask.to(dtype=hidden_resp.dtype).unsqueeze(-1)
        denom = mask.sum(dim=1).clamp(min=1.0)
        seq_repr = (hidden_resp * mask).sum(dim=1) / denom
        return F.normalize(seq_repr, p=2, dim=-1)

    def _compute_meta_regularization(
        self,
        model_inputs: dict,
        response_mask: torch.Tensor,
        source_id: torch.Tensor,
        seq_repr: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        Compute ConML-style support/query meta regularization:
        - intra-source consistency on query samples (prototype consistency)
        - inter-source prototype separation penalty (source discrimination via low coupling)
        """
        device = response_mask.device
        zero = response_mask.new_zeros((), dtype=torch.float32)

        if source_id.numel() < 2:
            return zero, {
                "actor/meta_loss": 0.0,
                "actor/meta_intra": 0.0,
                "actor/meta_inter": 0.0,
                "actor/meta_source_ce": 0.0,
                "actor/meta_proto_mse": 0.0,
                "actor/meta_num_sources": float(torch.unique(source_id).numel()),
                "actor/meta_bank_size": float(len(self._meta_proto_bank)),
                "actor/meta_repr_last_layer": 1.0 if self.meta_repr_type == "last_layer" else 0.0,
            }

        if seq_repr is None:
            seq_repr = self._compute_sequence_repr(model_inputs=model_inputs, response_mask=response_mask)
        seq_repr = F.normalize(seq_repr, p=2, dim=-1)
        unique_sources = torch.unique(source_id)

        current_proto: dict[int, torch.Tensor] = {}
        intra_terms: list[torch.Tensor] = []

        for sid_tensor in unique_sources:
            sid = int(sid_tensor.item())
            idx = torch.nonzero(source_id == sid_tensor, as_tuple=False).squeeze(-1)
            n = idx.numel()
            if n == 0:
                continue
            support_n = max(1, int(round(n * self.meta_support_ratio)))
            support_n = min(support_n, n)
            if support_n >= n and n > 1:
                support_n = n - 1

            support_idx = idx[:support_n]
            query_idx = idx[support_n:]
            proto = F.normalize(seq_repr[support_idx].mean(dim=0), p=2, dim=-1)
            current_proto[sid] = proto

            if query_idx.numel() > 0:
                q_repr = seq_repr[query_idx]
                cos_sim = (q_repr * proto.detach().unsqueeze(0)).sum(dim=-1)
                intra_terms.append((1.0 - cos_sim).mean())

        if intra_terms:
            d_in = torch.stack(intra_terms).mean()
        else:
            d_in = zero

        d_out = zero
        if len(current_proto) >= 2:
            proto_mat = torch.stack([F.normalize(p, p=2, dim=-1) for p in current_proto.values()], dim=0)
            sim = torch.matmul(proto_mat, proto_mat.transpose(0, 1))
            n_src = proto_mat.size(0)
            off_diag_sum = sim.sum() - torch.diagonal(sim, 0).sum()
            d_out = off_diag_sum / max(n_src * (n_src - 1), 1)

        # ConML-style objective: base loss is outside; this meta term adds intra + inter constraints.
        meta_loss = self.meta_proto_coef * d_in + self.meta_source_coef * d_out

        self._update_meta_proto_bank(current_proto)

        meta_metrics = {
            "actor/meta_loss": meta_loss.detach().item(),
            "actor/meta_intra": d_in.detach().item(),
            "actor/meta_inter": d_out.detach().item(),
            # Compatibility aliases for existing dashboards / outer-EMA path.
            "actor/meta_proto_mse": d_in.detach().item(),
            "actor/meta_source_ce": d_out.detach().item(),
            "actor/meta_num_sources": float(unique_sources.numel()),
            "actor/meta_bank_size": float(len(self._meta_proto_bank)),
            "actor/meta_repr_last_layer": 1.0 if self.meta_repr_type == "last_layer" else 0.0,
        }
        return meta_loss, meta_metrics

    def _update_meta_proto_bank(self, current_proto: dict[int, torch.Tensor]) -> None:
        """Update prototype memory bank (EMA), detached from gradient graph."""
        with torch.no_grad():
            for sid, proto in current_proto.items():
                proto_cpu = proto.detach().to(device="cpu")
                if sid not in self._meta_proto_bank:
                    self._meta_proto_bank[sid] = proto_cpu
                else:
                    self._meta_proto_bank[sid] = (
                        self.meta_proto_momentum * self._meta_proto_bank[sid]
                        + (1.0 - self.meta_proto_momentum) * proto_cpu
                    )

    def _build_meta_mini_batch_context(self, micro_batches: list[DataProto], temperature: float = 1.0) -> dict | None:
        """Build support/query partitions and detached prototypes using the whole PPO mini-batch."""
        if not micro_batches:
            return None

        offsets: list[tuple[int, int]] = []
        source_chunks: list[torch.Tensor] = []
        repr_chunks: list[torch.Tensor] = []

        start = 0
        for micro_batch in micro_batches:
            bsz = len(micro_batch)
            end = start + bsz
            offsets.append((start, end))
            start = end

            if "source_id" in micro_batch.batch.keys():
                sid = micro_batch.batch["source_id"].detach().to(device="cpu", dtype=torch.long)
            elif "data_source" in micro_batch.non_tensor_batch:
                sid = self._encode_data_sources(micro_batch.non_tensor_batch["data_source"], device=torch.device("cpu"))
                micro_batch.batch["source_id"] = sid
            else:
                return None
            source_chunks.append(sid)

            with torch.no_grad():
                micro_batch_device = micro_batch.to(get_device_id())
                model_inputs = {**micro_batch_device.batch, **micro_batch_device.non_tensor_batch}
                response_mask = model_inputs["response_mask"]
                if self.meta_repr_type == "log_prob":
                    _, log_prob = self._forward_micro_batch(
                        model_inputs,
                        temperature=temperature,
                        calculate_entropy=False,
                    )
                    seq_repr = self._compute_sequence_repr_from_log_prob(log_prob=log_prob, response_mask=response_mask)
                else:
                    seq_repr = self._compute_sequence_repr(model_inputs=model_inputs, response_mask=response_mask)
                repr_chunks.append(seq_repr.detach().to(device="cpu", dtype=torch.float32))

        source_id_all = torch.cat(source_chunks, dim=0)
        seq_repr_all = torch.cat(repr_chunks, dim=0)
        total_n = source_id_all.numel()
        unique_sources = torch.unique(source_id_all)

        current_proto: dict[int, torch.Tensor] = {}
        query_mask = torch.zeros((total_n,), dtype=torch.bool)

        for sid_tensor in unique_sources:
            sid = int(sid_tensor.item())
            idx = torch.nonzero(source_id_all == sid_tensor, as_tuple=False).squeeze(-1)
            n = idx.numel()
            if n == 0:
                continue
            support_n = max(1, int(round(n * self.meta_support_ratio)))
            support_n = min(support_n, n)
            if support_n >= n and n > 1:
                support_n = n - 1

            support_idx = idx[:support_n]
            query_idx = idx[support_n:]
            current_proto[sid] = seq_repr_all[support_idx].mean(dim=0)
            if query_idx.numel() > 0:
                query_mask[query_idx] = True

        # Update prototype bank once per logical mini-batch.
        self._update_meta_proto_bank(current_proto)

        return {
            "offsets": offsets,
            "source_id_all": source_id_all,
            "query_mask": query_mask,
            "current_proto": current_proto,
            "num_sources": float(unique_sources.numel()),
        }

    def _compute_meta_regularization_with_context(
        self,
        model_inputs: dict,
        response_mask: torch.Tensor,
        source_id: torch.Tensor,
        mini_ctx: dict,
        micro_start: int,
        micro_end: int,
        seq_repr: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute ConML-style meta loss for one micro-batch using mini-batch-level support/query context."""
        device = response_mask.device
        zero = response_mask.new_zeros((), dtype=torch.float32)

        local_query_mask = mini_ctx["query_mask"][micro_start:micro_end].to(device=device)
        num_sources = float(mini_ctx.get("num_sources", float(torch.unique(source_id).numel())))

        if source_id.numel() < 2 or local_query_mask.sum().item() == 0:
            return zero, {
                "actor/meta_loss": 0.0,
                "actor/meta_intra": 0.0,
                "actor/meta_inter": 0.0,
                "actor/meta_source_ce": 0.0,
                "actor/meta_proto_mse": 0.0,
                "actor/meta_num_sources": num_sources,
                "actor/meta_bank_size": float(len(self._meta_proto_bank)),
                "actor/meta_repr_last_layer": 1.0 if self.meta_repr_type == "last_layer" else 0.0,
            }

        if seq_repr is None:
            seq_repr = self._compute_sequence_repr(model_inputs=model_inputs, response_mask=response_mask)
        seq_repr = F.normalize(seq_repr, p=2, dim=-1)
        query_idx = torch.nonzero(local_query_mask, as_tuple=False).squeeze(-1)
        if query_idx.numel() == 0:
            return zero, {
                "actor/meta_loss": 0.0,
                "actor/meta_intra": 0.0,
                "actor/meta_inter": 0.0,
                "actor/meta_source_ce": 0.0,
                "actor/meta_proto_mse": 0.0,
                "actor/meta_num_sources": num_sources,
                "actor/meta_bank_size": float(len(self._meta_proto_bank)),
                "actor/meta_repr_last_layer": 1.0 if self.meta_repr_type == "last_layer" else 0.0,
            }

        q_repr = seq_repr[query_idx]
        q_sid = source_id[query_idx]

        intra_terms: list[torch.Tensor] = []
        for sid_tensor in torch.unique(q_sid):
            sid = int(sid_tensor.item())
            proto_cpu = mini_ctx["current_proto"].get(sid, None)
            if proto_cpu is None:
                continue
            local_q = q_repr[q_sid == sid_tensor]
            if local_q.numel() == 0:
                continue
            proto = F.normalize(proto_cpu.to(device=device, dtype=local_q.dtype), p=2, dim=-1)
            cos_sim = (local_q * proto.unsqueeze(0)).sum(dim=-1)
            intra_terms.append((1.0 - cos_sim).mean())

        if intra_terms:
            d_in = torch.stack(intra_terms).mean()
        else:
            d_in = zero

        # Use whole mini-batch prototypes for inter-source coupling term.
        d_out = zero
        current_proto = mini_ctx.get("current_proto", {})
        if len(current_proto) >= 2:
            proto_mat = torch.stack(
                [F.normalize(p.to(device=device, dtype=q_repr.dtype), p=2, dim=-1) for p in current_proto.values()],
                dim=0,
            )
            sim = torch.matmul(proto_mat, proto_mat.transpose(0, 1))
            n_src = proto_mat.size(0)
            off_diag_sum = sim.sum() - torch.diagonal(sim, 0).sum()
            d_out = off_diag_sum / max(n_src * (n_src - 1), 1)

        meta_loss = self.meta_proto_coef * d_in + self.meta_source_coef * d_out
        meta_metrics = {
            "actor/meta_loss": meta_loss.detach().item(),
            "actor/meta_intra": d_in.detach().item(),
            "actor/meta_inter": d_out.detach().item(),
            # Compatibility aliases for existing dashboards / outer-EMA path.
            "actor/meta_proto_mse": d_in.detach().item(),
            "actor/meta_source_ce": d_out.detach().item(),
            "actor/meta_num_sources": num_sources,
            "actor/meta_bank_size": float(len(self._meta_proto_bank)),
            "actor/meta_repr_last_layer": 1.0 if self.meta_repr_type == "last_layer" else 0.0,
        }
        return meta_loss, meta_metrics

    def _zscore_vector(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean()
        std = x.std(unbiased=False)
        return (x - mean) / (std + 1e-6)

    def _compute_query_mask_by_source(self, source_id: torch.Tensor) -> torch.Tensor:
        """Build a per-source query split mask for outer meta objective."""
        query_mask = torch.zeros_like(source_id, dtype=torch.bool)
        query_ratio = float(np.clip(self.outer_meta_query_ratio, 0.0, 1.0))

        unique_sources = torch.unique(source_id)
        for sid_tensor in unique_sources:
            idx = torch.nonzero(source_id == sid_tensor, as_tuple=False).squeeze(-1)
            n = idx.numel()
            if n <= 1:
                query_mask[idx] = True
                continue
            query_n = int(round(n * query_ratio))
            query_n = max(1, min(query_n, n - 1))
            perm = torch.randperm(n, device=source_id.device)
            q_idx = idx[perm[:query_n]]
            query_mask[q_idx] = True

        if not query_mask.any():
            query_mask = torch.ones_like(source_id, dtype=torch.bool)
        return query_mask

    @staticmethod
    def _compute_seq_token_mean_losses(pg_token_losses: torch.Tensor, response_mask: torch.Tensor) -> torch.Tensor:
        seq_len = response_mask.sum(dim=-1).clamp(min=1.0)
        return (pg_token_losses * response_mask).sum(dim=-1) / seq_len

    def _safe_agg_loss(
        self,
        loss_mat: torch.Tensor,
        loss_mask: torch.Tensor,
        loss_agg_mode: str,
    ) -> torch.Tensor:
        """Aggregate masked loss robustly when a micro-batch has zero valid tokens.

        In MCPO support/query split, some micro-batches can legally have no support/query
        samples. For token-mean style aggregation, that can lead to 0/0 -> NaN.
        Return a graph-connected zero scalar in that case to keep backward topology stable.
        """
        mask_sum = loss_mask.sum()
        if int(mask_sum.item()) == 0:
            return (loss_mat * 0.0).sum()
        return agg_loss(
            loss_mat=loss_mat,
            loss_mask=loss_mask,
            loss_agg_mode=loss_agg_mode,
            **self.config.global_batch_info,
        )

    def _compute_token_pg_losses(
        self,
        loss_mode: str,
        old_log_prob: torch.Tensor,
        log_prob: torch.Tensor,
        advantages: torch.Tensor,
        response_mask: torch.Tensor,
        rollout_is_weights: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Recompute token-level pg losses for sample-wise weighting."""
        if loss_mode == "vanilla":
            clip_ratio = self.config.clip_ratio
            clip_ratio_low = self.config.clip_ratio_low if self.config.clip_ratio_low is not None else clip_ratio
            clip_ratio_high = self.config.clip_ratio_high if self.config.clip_ratio_high is not None else clip_ratio
            clip_ratio_c = self.config.get("clip_ratio_c", 3.0)

            negative_approx_kl = torch.clamp(log_prob - old_log_prob, min=-20.0, max=20.0)
            ratio = torch.exp(negative_approx_kl)
            pg_losses1 = -advantages * ratio
            pg_losses2 = -advantages * torch.clamp(ratio, 1 - clip_ratio_low, 1 + clip_ratio_high)
            clip_pg_losses1 = torch.maximum(pg_losses1, pg_losses2)
            pg_losses3 = -advantages * clip_ratio_c
            clip_pg_losses2 = torch.min(pg_losses3, clip_pg_losses1)
            pg_losses = torch.where(advantages < 0, clip_pg_losses2, clip_pg_losses1)
        elif loss_mode == "gspo":
            clip_ratio_low = self.config.clip_ratio_low if self.config.clip_ratio_low is not None else self.config.clip_ratio
            clip_ratio_high = self.config.clip_ratio_high if self.config.clip_ratio_high is not None else self.config.clip_ratio

            negative_approx_kl = log_prob - old_log_prob
            seq_lengths = torch.sum(response_mask, dim=-1).clamp(min=1)
            negative_approx_kl_seq = torch.sum(negative_approx_kl * response_mask, dim=-1) / seq_lengths
            log_seq_importance_ratio = log_prob - log_prob.detach() + negative_approx_kl_seq.detach().unsqueeze(-1)
            log_seq_importance_ratio = torch.clamp(log_seq_importance_ratio, max=10.0)
            seq_importance_ratio = torch.exp(log_seq_importance_ratio)
            pg_losses1 = -advantages * seq_importance_ratio
            pg_losses2 = -advantages * torch.clamp(seq_importance_ratio, 1 - clip_ratio_low, 1 + clip_ratio_high)
            pg_losses = torch.maximum(pg_losses1, pg_losses2)
        elif loss_mode == "sapo":
            tau_pos = torch.as_tensor(self.config.tau_pos, dtype=advantages.dtype, device=advantages.device)
            tau_neg = torch.as_tensor(self.config.tau_neg, dtype=advantages.dtype, device=advantages.device)
            negative_approx_kl = torch.clamp(log_prob - old_log_prob, min=-20.0, max=20.0)
            ratio = torch.exp(negative_approx_kl)
            taus = torch.where(advantages > 0, tau_pos, tau_neg)
            gates = torch.sigmoid(taus * (ratio - 1.0)) * (4.0 / taus)
            pg_losses = -gates * advantages
        elif loss_mode in {"gpg", "reinforce"}:
            pg_losses = -log_prob * advantages
        else:
            return None

        if rollout_is_weights is not None:
            pg_losses = pg_losses * rollout_is_weights
        if not torch.isfinite(pg_losses).all():
            pg_losses = torch.nan_to_num(pg_losses, nan=0.0, posinf=0.0, neginf=0.0)
        return pg_losses

    def _mcpo_build_support_query_masks(
        self,
        source_id_all: torch.Tensor,
        explicit_support_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build source-wise support/query split for one logical mini-batch task."""
        if explicit_support_mask is not None:
            support_mask = explicit_support_mask.to(device=source_id_all.device, dtype=torch.bool)
            if support_mask.shape != source_id_all.shape:
                raise ValueError(
                    f"MCPO explicit support mask shape mismatch: {support_mask.shape} vs {source_id_all.shape}"
                )
            query_mask = ~support_mask
            if not support_mask.any():
                support_mask = torch.ones_like(source_id_all, dtype=torch.bool)
            if not query_mask.any():
                query_mask = support_mask.clone()
            return support_mask, query_mask

        support_mask = torch.zeros_like(source_id_all, dtype=torch.bool)
        query_mask = torch.zeros_like(source_id_all, dtype=torch.bool)
        support_ratio = float(np.clip(self.mcpo_support_ratio, 0.0, 1.0))

        unique_sources = torch.unique(source_id_all)
        for sid_tensor in unique_sources:
            idx = torch.nonzero(source_id_all == sid_tensor, as_tuple=False).squeeze(-1)
            n = idx.numel()
            if n == 0:
                continue
            if n == 1:
                support_mask[idx] = True
                query_mask[idx] = True
                continue
            support_n = int(round(n * support_ratio))
            support_n = max(1, min(support_n, n - 1))
            perm = torch.randperm(n, device=source_id_all.device)
            support_idx = idx[perm[:support_n]]
            query_idx = idx[perm[support_n:]]
            support_mask[support_idx] = True
            query_mask[query_idx] = True

        if not query_mask.any():
            query_mask = support_mask.clone()
        return support_mask, query_mask

    def _mcpo_compute_seq_repr(
        self,
        model_inputs: dict,
        response_mask: torch.Tensor,
        log_prob: torch.Tensor,
    ) -> torch.Tensor:
        """Compute sequence representation for MCPO contrastive objective."""
        if self.mcpo_repr_type == "log_prob":
            return self._compute_sequence_repr_from_log_prob(log_prob=log_prob, response_mask=response_mask)
        if self.mcpo_repr_type in {"embedding", "last_layer"}:
            prev_repr_type = self.meta_repr_type
            self.meta_repr_type = self.mcpo_repr_type
            try:
                return self._compute_sequence_repr(model_inputs=model_inputs, response_mask=response_mask)
            finally:
                self.meta_repr_type = prev_repr_type
        return self._compute_sequence_repr_from_log_prob(log_prob=log_prob, response_mask=response_mask)

    def _mcpo_compute_contrastive_terms(
        self,
        seq_repr_all: torch.Tensor,
        source_id_all: torch.Tensor,
        support_mask_all: torch.Tensor,
        query_mask_all: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        """Compute ConML contrastive terms on one logical mini-batch task."""
        seq_repr_all = F.normalize(seq_repr_all, p=2, dim=-1)
        unique_sources = torch.unique(source_id_all)

        proto_map: dict[int, torch.Tensor] = {}
        c_in_terms: list[torch.Tensor] = []
        for sid_tensor in unique_sources:
            sid = int(sid_tensor.item())
            sid_mask = source_id_all == sid_tensor
            support_sid_mask = sid_mask & support_mask_all
            if support_sid_mask.any():
                support_repr = seq_repr_all[support_sid_mask]
            else:
                support_repr = seq_repr_all[sid_mask]
            if support_repr.numel() == 0:
                continue
            proto = F.normalize(support_repr.mean(dim=0), p=2, dim=-1)
            proto_map[sid] = proto

            query_sid_mask = sid_mask & query_mask_all
            if query_sid_mask.any():
                q_repr = seq_repr_all[query_sid_mask]
                c_in_terms.append((q_repr * proto.unsqueeze(0)).sum(dim=-1).mean())

        if c_in_terms:
            c_in = torch.stack(c_in_terms).mean()
            d_in = 1.0 - c_in
        else:
            d_in = seq_repr_all.new_zeros(())
            c_in = seq_repr_all.new_zeros(())

        if len(proto_map) >= 2:
            proto_mat = torch.stack([proto_map[sid] for sid in sorted(proto_map.keys())], dim=0)
            sim = torch.matmul(proto_mat, proto_mat.transpose(0, 1))
            n_src = proto_mat.size(0)
            off_diag_sum = sim.sum() - torch.diagonal(sim, 0).sum()
            c_out = off_diag_sum / max(n_src * (n_src - 1), 1)
        else:
            c_out = seq_repr_all.new_zeros(())
        d_out = c_out

        metrics = {
            "actor/mcpo_c_in": c_in.detach().item(),
            "actor/mcpo_c_out": c_out.detach().item(),
            "actor/mcpo_d_in": d_in.detach().item(),
            "actor/mcpo_d_out": d_out.detach().item(),
            "actor/mcpo_num_sources": float(unique_sources.numel()),
        }
        return d_in, d_out, metrics

    def _mcpo_compute_outer_grad_seq_repr(
        self,
        model_inputs: dict,
        response_mask: torch.Tensor,
        log_prob: torch.Tensor,
    ) -> torch.Tensor:
        """Compute a backward-safe sequence representation for MCPO outer contrastive gradients."""
        if self.mcpo_outer_grad_repr_type == "log_prob":
            return self._compute_sequence_repr_from_log_prob(log_prob=log_prob, response_mask=response_mask)
        return self._mcpo_compute_seq_repr(
            model_inputs=model_inputs,
            response_mask=response_mask,
            log_prob=log_prob,
        )

    def _mcpo_build_detached_contrastive_context(
        self,
        micro_batches: list[DataProto],
        source_id_all: torch.Tensor,
        support_mask_all: torch.Tensor,
        query_mask_all: torch.Tensor,
        temperature: float,
    ) -> dict | None:
        """Build detached support prototypes and full-batch contrastive metrics for outer MCPO stage.

        This avoids retaining the whole query-stage autograd graph across all micro-batches.
        """
        if not micro_batches:
            return None

        repr_chunks_cpu: list[torch.Tensor] = []
        with torch.no_grad():
            for micro_batch in micro_batches:
                micro_batch = micro_batch.to(get_device_id())
                model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
                response_mask = model_inputs["response_mask"]
                _, log_prob = self._forward_micro_batch(
                    model_inputs,
                    temperature=temperature,
                    calculate_entropy=False,
                )
                # Keep detached prototypes in the same feature space as the outer-gradient repr.
                # Otherwise we may hit shape mismatch (e.g. log_prob dim vs hidden_size dim).
                seq_repr = self._mcpo_compute_outer_grad_seq_repr(
                    model_inputs=model_inputs,
                    response_mask=response_mask,
                    log_prob=log_prob,
                )
                repr_chunks_cpu.append(seq_repr.detach().to(device="cpu", dtype=torch.float32))

        if not repr_chunks_cpu:
            return None

        seq_repr_all_cpu = torch.cat(repr_chunks_cpu, dim=0)
        source_id_all_cpu = source_id_all.detach().to(device="cpu", dtype=torch.long)
        support_mask_all_cpu = support_mask_all.detach().to(device="cpu", dtype=torch.bool)
        query_mask_all_cpu = query_mask_all.detach().to(device="cpu", dtype=torch.bool)

        d_in, d_out, metrics = self._mcpo_compute_contrastive_terms(
            seq_repr_all=seq_repr_all_cpu,
            source_id_all=source_id_all_cpu,
            support_mask_all=support_mask_all_cpu,
            query_mask_all=query_mask_all_cpu,
        )

        proto_map: dict[int, torch.Tensor] = {}
        unique_sources = torch.unique(source_id_all_cpu)
        for sid_tensor in unique_sources:
            sid = int(sid_tensor.item())
            sid_mask = source_id_all_cpu == sid_tensor
            support_sid_mask = sid_mask & support_mask_all_cpu
            if support_sid_mask.any():
                support_repr = seq_repr_all_cpu[support_sid_mask]
            else:
                support_repr = seq_repr_all_cpu[sid_mask]
            if support_repr.numel() == 0:
                continue
            proto_map[sid] = F.normalize(support_repr.mean(dim=0), p=2, dim=-1)

        return {
            "proto_map": proto_map,
            "d_in": d_in.detach().to(device="cpu", dtype=torch.float32),
            "d_out": d_out.detach().to(device="cpu", dtype=torch.float32),
            "metrics": metrics,
        }

    def _mcpo_compute_local_query_contrastive_loss(
        self,
        seq_repr: torch.Tensor,
        source_id: torch.Tensor,
        query_seq_mask: torch.Tensor,
        proto_map: dict[int, torch.Tensor],
    ) -> torch.Tensor:
        """Approximate outer contrastive gradient using detached support prototypes and current query reprs."""
        seq_repr = F.normalize(seq_repr, p=2, dim=-1)
        query_idx = torch.nonzero(query_seq_mask, as_tuple=False).squeeze(-1)
        if query_idx.numel() == 0 or not proto_map:
            return (seq_repr * 0.0).sum()

        q_repr = seq_repr[query_idx]
        q_sid = source_id[query_idx]
        terms: list[torch.Tensor] = []
        for sid_tensor in torch.unique(q_sid):
            sid = int(sid_tensor.item())
            proto_cpu = proto_map.get(sid, None)
            if proto_cpu is None:
                continue
            local_q = q_repr[q_sid == sid_tensor]
            if local_q.numel() == 0:
                continue
            proto = F.normalize(proto_cpu.to(device=local_q.device, dtype=local_q.dtype), p=2, dim=-1)
            if local_q.shape[-1] != proto.shape[-1]:
                logger.warning(
                    "Skip MCPO local contrastive term due to repr dim mismatch: query_dim=%d, proto_dim=%d, source_id=%d",
                    int(local_q.shape[-1]),
                    int(proto.shape[-1]),
                    sid,
                )
                continue
            terms.append((1.0 - (local_q * proto.unsqueeze(0)).sum(dim=-1)).mean())

        if not terms:
            return (seq_repr * 0.0).sum()
        return torch.stack(terms).mean()

    def _update_policy_mcpo(self, mini_batches: list[DataProto], temperature: float, on_policy: bool) -> dict:
        """Run per-source first-order MAML-style GRPO update."""
        metrics = {
            "actor/pg_loss": 0.0,
            "actor/kl_loss": 0.0,
            "actor/mcpo_inner_loss": 0.0,
            "actor/mcpo_outer_query_loss": 0.0,
            "actor/mcpo_contrastive_loss": 0.0,
            "actor/mcpo_outer_total_loss": 0.0,
            "actor/mcpo_inner_grad_norm": 0.0,
            "actor/mcpo_outer_grad_norm": 0.0,
            "actor/mcpo_c_in": 0.0,
            "actor/mcpo_c_out": 0.0,
            "actor/mcpo_d_in": 0.0,
            "actor/mcpo_d_out": 0.0,
            "actor/mcpo_num_sources": 0.0,
        }

        loss_mode = self.config.policy_loss.get("loss_mode", "vanilla")
        pg_loss_agg_mode = "seq-mean-token-mean" if loss_mode in {"gspo", "sapo"} else self.config.loss_agg_mode

        source_update_count = 0
        inner_grad_count = 0
        outer_grad_count = 0

        for _ in range(self.config.ppo_epochs):
            for mini_batch in mini_batches:
                if self.config.use_dynamic_bsz:
                    max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    micro_batches, _ = prepare_dynamic_batch(mini_batch, max_token_len=max_token_len)
                else:
                    micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)

                source_chunks: list[torch.Tensor] = []
                support_flag_chunks: list[torch.Tensor] = []
                offsets: list[tuple[int, int]] = []
                start = 0
                for source_micro_batch in micro_batches:
                    if "source_id" in source_micro_batch.batch.keys():
                        sid = source_micro_batch.batch["source_id"].to(dtype=torch.long)
                    elif "data_source" in source_micro_batch.non_tensor_batch:
                        sid = self._encode_data_sources(
                            source_micro_batch.non_tensor_batch["data_source"],
                            device=torch.device("cpu"),
                        )
                        source_micro_batch.batch["source_id"] = sid
                    else:
                        sid = torch.zeros((len(source_micro_batch),), dtype=torch.long)
                        source_micro_batch.batch["source_id"] = sid
                    bsz = sid.numel()
                    offsets.append((start, start + bsz))
                    start += bsz
                    source_chunks.append(sid)
                    if "mcpo_is_support" in source_micro_batch.batch.keys():
                        support_flag_chunks.append(source_micro_batch.batch["mcpo_is_support"].to(dtype=torch.bool))

                local_has_chunks = 1 if source_chunks else 0
                if torch.distributed.is_initialized():
                    has_chunks = torch.tensor([local_has_chunks], device=get_device_id(), dtype=torch.int32)
                    torch.distributed.all_reduce(has_chunks, op=torch.distributed.ReduceOp.MIN)
                    if not bool(has_chunks.item()):
                        # Keep all ranks on the same control-flow branch to avoid collective desync.
                        continue
                elif not source_chunks:
                    continue

                source_id_all = torch.cat(source_chunks, dim=0).to(device=get_device_id(), dtype=torch.long)
                explicit_support_mask = None
                if support_flag_chunks:
                    explicit_support_mask = torch.cat(support_flag_chunks, dim=0).to(device=get_device_id())
                support_mask_all, query_mask_all = self._mcpo_build_support_query_masks(
                    source_id_all,
                    explicit_support_mask=explicit_support_mask,
                )

                # Disable single-cache reuse in task-wise FOMAML path.
                self._mcpo_cached_rollout_inner_updates = None
                self._mcpo_cached_rollout_inner_loss = 0.0
                self._mcpo_cached_rollout_inner_grad_norm = 0.0
                self._mcpo_cached_rollout_support_size = 0

                local_unique_sources = torch.unique(source_id_all)
                if torch.distributed.is_initialized():
                    local_len = torch.tensor([local_unique_sources.numel()], device=get_device_id(), dtype=torch.long)
                    world_size = torch.distributed.get_world_size()
                    all_lens = [torch.zeros_like(local_len) for _ in range(world_size)]
                    torch.distributed.all_gather(all_lens, local_len)
                    max_len = int(torch.stack(all_lens).max().item())
                    padded = torch.full((max_len,), -1, device=get_device_id(), dtype=torch.long)
                    if local_unique_sources.numel() > 0:
                        padded[: local_unique_sources.numel()] = local_unique_sources
                    all_padded = [torch.full_like(padded, -1) for _ in range(world_size)]
                    torch.distributed.all_gather(all_padded, padded)
                    global_source_ids = torch.unique(torch.cat(all_padded, dim=0))
                    global_source_ids = global_source_ids[global_source_ids >= 0]
                else:
                    global_source_ids = local_unique_sources

                task_source_ids: list[int] = []
                for sid_tensor in global_source_ids:
                    sid = int(sid_tensor.item())
                    local_sid_mask = source_id_all == sid
                    local_has_support = int(bool((support_mask_all & local_sid_mask).any().item()))
                    local_has_query = int(bool((query_mask_all & local_sid_mask).any().item()))
                    if torch.distributed.is_initialized():
                        has_flags = torch.tensor(
                            [local_has_support, local_has_query],
                            device=get_device_id(),
                            dtype=torch.int32,
                        )
                        torch.distributed.all_reduce(has_flags, op=torch.distributed.ReduceOp.MAX)
                        has_support = bool(has_flags[0].item())
                        has_query = bool(has_flags[1].item())
                    else:
                        has_support = bool(local_has_support)
                        has_query = bool(local_has_query)
                    if has_support and has_query:
                        task_source_ids.append(sid)

                if not task_source_ids:
                    continue

                self.actor_optimizer.zero_grad(set_to_none=True)
                has_outer_objective = False

                for sid in task_source_ids:
                    proto_sum: torch.Tensor | None = None
                    proto_cnt = 0
                    inner_loss_acc: torch.Tensor | None = None
                    inner_micro_count = 0

                    for mb_idx, micro_batch in enumerate(micro_batches):
                        micro_batch = micro_batch.to(get_device_id())
                        model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
                        response_mask = model_inputs["response_mask"]
                        local_source_id = source_id_all[offsets[mb_idx][0] : offsets[mb_idx][1]]
                        support_seq_mask = support_mask_all[offsets[mb_idx][0] : offsets[mb_idx][1]] & (
                            local_source_id == sid
                        )
                        support_idx = torch.nonzero(support_seq_mask, as_tuple=False).squeeze(-1)
                        force_zero_support_loss = False
                        if support_idx.numel() == 0:
                            # Keep FSDP collectives aligned across ranks even when this rank has no
                            # support samples for the current source.
                            support_idx = torch.zeros((1,), device=response_mask.device, dtype=torch.long)
                            force_zero_support_loss = True

                        support_inputs = self._mcpo_slice_model_inputs_rows(
                            model_inputs=model_inputs,
                            row_idx=support_idx,
                            batch_size=response_mask.size(0),
                        )
                        support_response_mask = support_inputs["response_mask"]
                        _, support_log_prob = self._forward_micro_batch(
                            support_inputs, temperature=temperature, calculate_entropy=False
                        )
                        if hasattr(self.config, "use_rollout_log_probs") and self.config.use_rollout_log_probs:
                            support_old_log_prob = support_inputs["old_log_probs"]
                        else:
                            support_old_log_prob = support_log_prob.detach() if on_policy else support_inputs["old_log_probs"]

                        support_advantages = support_inputs["advantages"]
                        support_rollout_is_weights = support_inputs.get("rollout_is_weights", None)
                        support_pg_token_losses = self._compute_token_pg_losses(
                            loss_mode=loss_mode,
                            old_log_prob=support_old_log_prob,
                            log_prob=support_log_prob,
                            advantages=support_advantages,
                            response_mask=support_response_mask,
                            rollout_is_weights=support_rollout_is_weights,
                        )
                        if support_pg_token_losses is None:
                            raise ValueError(f"Unsupported MCPO loss_mode={loss_mode}")

                        support_loss = self._safe_agg_loss(
                            loss_mat=support_pg_token_losses,
                            loss_mask=support_response_mask,
                            loss_agg_mode=pg_loss_agg_mode,
                        )
                        if self.config.use_kl_loss:
                            support_ref_log_prob = support_inputs["ref_log_prob"]
                            support_kld = kl_penalty(
                                logprob=support_log_prob,
                                ref_logprob=support_ref_log_prob,
                                kl_penalty=self.config.kl_loss_type,
                            )
                            support_kl = self._safe_agg_loss(
                                loss_mat=support_kld,
                                loss_mask=support_response_mask,
                                loss_agg_mode=self.config.loss_agg_mode,
                            )
                            support_loss = support_loss + support_kl * self.config.kl_loss_coef
                        if force_zero_support_loss:
                            support_loss = support_loss * 0.0

                        inner_loss_acc = support_loss if inner_loss_acc is None else (inner_loss_acc + support_loss)
                        inner_micro_count += 1

                        if (not force_zero_support_loss) and self.mcpo_meta_beta != 0.0 and self.mcpo_in_coef != 0.0:
                            support_seq_repr = self._mcpo_compute_outer_grad_seq_repr(
                                model_inputs=support_inputs,
                                response_mask=support_response_mask,
                                log_prob=support_log_prob,
                            )
                            support_seq_repr = F.normalize(support_seq_repr, p=2, dim=-1).detach().to(
                                device=get_device_id(),
                                dtype=torch.float32,
                            )
                            sid_sum = support_seq_repr.sum(dim=0)
                            if proto_sum is None:
                                proto_sum = sid_sum
                            else:
                                proto_sum = proto_sum + sid_sum
                            proto_cnt += int(support_seq_repr.size(0))

                    if inner_loss_acc is None or inner_micro_count == 0:
                        inner_loss = source_id_all.new_zeros((), dtype=torch.float32)
                        inner_grad_norm = source_id_all.new_zeros((), dtype=torch.float32)
                        inner_updates: list[tuple[nn.Parameter, torch.Tensor, float]] = []
                    else:
                        inner_loss = inner_loss_acc / max(inner_micro_count, 1)
                        inner_grad_norm, inner_updates = self._mcpo_prepare_inner_adaptation_from_loss(inner_loss)
                        if inner_updates:
                            metrics["actor/mcpo_inner_grad_norm"] += float(inner_grad_norm.detach().item())
                            inner_grad_count += 1

                    metrics["actor/mcpo_inner_loss"] += float(inner_loss.detach().item())

                    proto_map: dict[int, torch.Tensor] = {}
                    if proto_sum is not None and proto_cnt > 0:
                        proto_map[sid] = F.normalize(proto_sum / float(proto_cnt), p=2, dim=-1).detach().to(
                            device="cpu",
                            dtype=torch.float32,
                        )

                    outer_query_loss_sum = 0.0
                    outer_kl_loss_sum = 0.0
                    query_cos_sum = 0.0
                    query_cos_cnt = 0

                    try:
                        num_outer_micro_batches = len(micro_batches)
                        for mb_idx, micro_batch in enumerate(micro_batches):
                            micro_batch = micro_batch.to(get_device_id())
                            model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
                            response_mask = model_inputs["response_mask"]
                            local_source_id = source_id_all[offsets[mb_idx][0] : offsets[mb_idx][1]]
                            query_seq_mask = query_mask_all[offsets[mb_idx][0] : offsets[mb_idx][1]] & (
                                local_source_id == sid
                            )
                            query_idx = torch.nonzero(query_seq_mask, as_tuple=False).squeeze(-1)
                            force_zero_loss = False
                            if query_idx.numel() == 0:
                                query_idx = torch.zeros((1,), device=response_mask.device, dtype=torch.long)
                                force_zero_loss = True

                            query_inputs = self._mcpo_slice_model_inputs_rows(
                                model_inputs=model_inputs,
                                row_idx=query_idx,
                                batch_size=response_mask.size(0),
                            )
                            query_response_mask = query_inputs["response_mask"]
                            query_source_id = local_source_id.index_select(0, query_idx)

                            _, query_log_prob = self._forward_micro_batch(
                                query_inputs,
                                temperature=temperature,
                                calculate_entropy=False,
                            )
                            if hasattr(self.config, "use_rollout_log_probs") and self.config.use_rollout_log_probs:
                                query_old_log_prob = query_inputs["old_log_probs"]
                            else:
                                query_old_log_prob = query_log_prob.detach() if on_policy else query_inputs["old_log_probs"]
                            query_advantages = query_inputs["advantages"]
                            query_rollout_is_weights = query_inputs.get("rollout_is_weights", None)
                            query_pg_token_losses = self._compute_token_pg_losses(
                                loss_mode=loss_mode,
                                old_log_prob=query_old_log_prob,
                                log_prob=query_log_prob,
                                advantages=query_advantages,
                                response_mask=query_response_mask,
                                rollout_is_weights=query_rollout_is_weights,
                            )
                            if query_pg_token_losses is None:
                                raise ValueError(f"Unsupported MCPO loss_mode={loss_mode}")

                            query_pg_loss = self._safe_agg_loss(
                                loss_mat=query_pg_token_losses,
                                loss_mask=query_response_mask,
                                loss_agg_mode=pg_loss_agg_mode,
                            )
                            if force_zero_loss:
                                query_pg_loss = query_pg_loss * 0.0

                            outer_query_loss_sum += float(query_pg_loss.detach().item())

                            local_contrastive_loss = query_pg_loss * 0.0
                            if (not force_zero_loss) and proto_map and self.mcpo_meta_beta != 0.0 and self.mcpo_in_coef != 0.0:
                                seq_repr = self._mcpo_compute_outer_grad_seq_repr(
                                    model_inputs=query_inputs,
                                    response_mask=query_response_mask,
                                    log_prob=query_log_prob,
                                )
                                seq_repr = F.normalize(seq_repr, p=2, dim=-1)
                                local_query_mask = torch.ones(
                                    (seq_repr.size(0),),
                                    dtype=torch.bool,
                                    device=seq_repr.device,
                                )
                                local_contrastive_loss = self._mcpo_compute_local_query_contrastive_loss(
                                    seq_repr=seq_repr,
                                    source_id=query_source_id,
                                    query_seq_mask=local_query_mask,
                                    proto_map=proto_map,
                                )
                                proto_cpu = proto_map[sid]
                                proto = F.normalize(
                                    proto_cpu.to(device=seq_repr.device, dtype=seq_repr.dtype),
                                    p=2,
                                    dim=-1,
                                )
                                if seq_repr.shape[-1] == proto.shape[-1]:
                                    cos_vals = (seq_repr * proto.unsqueeze(0)).sum(dim=-1)
                                    query_cos_sum += float(cos_vals.detach().sum().item())
                                    query_cos_cnt += int(cos_vals.numel())

                            total_loss = query_pg_loss + self.mcpo_meta_beta * self.mcpo_in_coef * local_contrastive_loss
                            if self.config.use_kl_loss:
                                query_ref_log_prob = query_inputs["ref_log_prob"]
                                query_kld = kl_penalty(
                                    logprob=query_log_prob,
                                    ref_logprob=query_ref_log_prob,
                                    kl_penalty=self.config.kl_loss_type,
                                )
                                query_kl = self._safe_agg_loss(
                                    loss_mat=query_kld,
                                    loss_mask=query_response_mask,
                                    loss_agg_mode=self.config.loss_agg_mode,
                                )
                                if force_zero_loss:
                                    query_kl = query_kl * 0.0
                                outer_kl_loss_sum += float(query_kl.detach().item())
                                total_loss = total_loss + query_kl * self.config.kl_loss_coef

                            total_loss = total_loss / max(len(task_source_ids) * num_outer_micro_batches, 1)
                            if self.scaler is not None:
                                self.scaler.scale(total_loss).backward()
                            else:
                                total_loss.backward()
                            has_outer_objective = True
                    finally:
                        self._mcpo_restore_inner_adaptation(inner_updates)

                    source_query_loss = outer_query_loss_sum / max(num_outer_micro_batches, 1)
                    source_kl_loss = outer_kl_loss_sum / max(num_outer_micro_batches, 1) if self.config.use_kl_loss else 0.0
                    if query_cos_cnt > 0:
                        c_in = query_cos_sum / max(query_cos_cnt, 1)
                        d_in = 1.0 - c_in
                    else:
                        c_in = 0.0
                        d_in = 0.0
                    c_out = 0.0
                    d_out = 0.0
                    contrastive_loss = self.mcpo_in_coef * d_in + self.mcpo_out_coef * d_out
                    source_total_loss = source_query_loss + self.mcpo_meta_beta * contrastive_loss
                    if self.config.use_kl_loss:
                        source_total_loss += source_kl_loss * self.config.kl_loss_coef

                    metrics["actor/pg_loss"] += source_query_loss
                    metrics["actor/mcpo_outer_query_loss"] += source_query_loss
                    metrics["actor/mcpo_contrastive_loss"] += contrastive_loss
                    metrics["actor/mcpo_outer_total_loss"] += source_total_loss
                    metrics["actor/mcpo_c_in"] += c_in
                    metrics["actor/mcpo_c_out"] += c_out
                    metrics["actor/mcpo_d_in"] += d_in
                    metrics["actor/mcpo_d_out"] += d_out
                    if self.config.use_kl_loss:
                        metrics["actor/kl_loss"] += source_kl_loss
                    source_update_count += 1

                if has_outer_objective:
                    outer_grad_norm = self._optimizer_step()
                    metrics["actor/mcpo_outer_grad_norm"] += float(outer_grad_norm.detach().item())
                    outer_grad_count += 1
                else:
                    self.actor_optimizer.zero_grad(set_to_none=True)

                metrics["actor/mcpo_num_sources"] += float(len(task_source_ids))

        if source_update_count > 0:
            metrics["actor/pg_loss"] /= source_update_count
            metrics["actor/kl_loss"] /= source_update_count
            metrics["actor/mcpo_inner_loss"] /= source_update_count
            metrics["actor/mcpo_outer_query_loss"] /= source_update_count
            metrics["actor/mcpo_contrastive_loss"] /= source_update_count
            metrics["actor/mcpo_outer_total_loss"] /= source_update_count
            metrics["actor/mcpo_c_in"] /= source_update_count
            metrics["actor/mcpo_c_out"] /= source_update_count
            metrics["actor/mcpo_d_in"] /= source_update_count
            metrics["actor/mcpo_d_out"] /= source_update_count
            metrics["actor/mcpo_num_sources"] /= source_update_count
        if inner_grad_count > 0:
            metrics["actor/mcpo_inner_grad_norm"] /= inner_grad_count
        if outer_grad_count > 0:
            metrics["actor/mcpo_outer_grad_norm"] /= outer_grad_count

        self.actor_optimizer.zero_grad(set_to_none=True)
        return metrics

    def _compute_meta_sample_scores_from_repr(
        self,
        seq_repr: torch.Tensor,
        source_id: torch.Tensor,
        update_proto_bank: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        """Compute per-sample meta-cognitive scores from sequence representations.

        - prototype consistency: cosine to source prototype (higher is better)
        - source discrimination: log p(source | repr, prototype bank) (higher is better)
        """
        bsz = source_id.size(0)
        device = source_id.device
        if bsz == 0:
            zero = source_id.new_zeros((0,), dtype=torch.float32)
            return zero, zero, {"actor/meta_pc_mean": 0.0, "actor/meta_sd_mean": 0.0}

        seq_repr = seq_repr.detach()
        seq_repr_norm = F.normalize(seq_repr, p=2, dim=-1)

        unique_sources = torch.unique(source_id)
        current_proto: dict[int, torch.Tensor] = {}
        for sid_tensor in unique_sources:
            sid = int(sid_tensor.item())
            idx = torch.nonzero(source_id == sid_tensor, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                continue
            current_proto[sid] = seq_repr_norm[idx].mean(dim=0)

        pc_scores = torch.zeros((bsz,), device=device, dtype=seq_repr_norm.dtype)
        for sid_tensor in unique_sources:
            sid = int(sid_tensor.item())
            proto = current_proto.get(sid, None)
            if proto is None:
                continue
            idx = torch.nonzero(source_id == sid_tensor, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                continue
            proto_norm = F.normalize(proto.detach().unsqueeze(0), p=2, dim=-1)
            pc_scores[idx] = (seq_repr_norm[idx] * proto_norm).sum(dim=-1)

        sd_scores = torch.zeros_like(pc_scores)
        bank_ids = sorted(set(self._meta_proto_bank.keys()) | set(current_proto.keys()))
        if len(bank_ids) >= 2:
            bank_vecs = []
            for sid in bank_ids:
                if sid in current_proto:
                    vec = current_proto[sid].detach()
                else:
                    vec = self._meta_proto_bank[sid].to(device=device, dtype=seq_repr_norm.dtype)
                bank_vecs.append(F.normalize(vec, p=2, dim=-1))
            bank_mat = torch.stack(bank_vecs, dim=0)
            sid_to_cls = {sid: i for i, sid in enumerate(bank_ids)}

            logits = torch.matmul(seq_repr_norm, bank_mat.transpose(0, 1)) / max(self.meta_temperature, 1e-6)
            log_probs = torch.log_softmax(logits, dim=-1)
            targets = torch.as_tensor([sid_to_cls[int(x.item())] for x in source_id], device=device, dtype=torch.long)
            sd_scores = log_probs[torch.arange(bsz, device=device), targets]

        if update_proto_bank:
            # Keep prototype bank as slow-moving memory for meta-cognitive geometry.
            self._update_meta_proto_bank(current_proto)

        metrics = {
            "actor/meta_pc_mean": pc_scores.detach().mean().item(),
            "actor/meta_sd_mean": sd_scores.detach().mean().item(),
        }
        return pc_scores.detach(), sd_scores.detach(), metrics

    def _compute_meta_sample_scores(
        self,
        model_inputs: dict,
        response_mask: torch.Tensor,
        source_id: torch.Tensor,
        seq_repr: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        """Compute per-sample prototype consistency and source discrimination scores."""
        if seq_repr is None:
            with torch.no_grad():
                seq_repr = self._compute_sequence_repr(model_inputs=model_inputs, response_mask=response_mask)
        return self._compute_meta_sample_scores_from_repr(seq_repr=seq_repr, source_id=source_id, update_proto_bank=True)

    def _compute_meta_gradient_sample_weights(
        self,
        model_inputs: dict,
        source_id: torch.Tensor,
        response_mask: torch.Tensor,
        advantages: torch.Tensor,
        seq_pg_losses: torch.Tensor,
        seq_repr: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, float]]:
        """Compute sample-wise pg weights and outer meta-gradient objective."""
        bsz = source_id.size(0)
        device = source_id.device
        uniform_weights = torch.full((bsz,), 1.0 / max(bsz, 1), device=device, dtype=torch.float32)

        if (
            bsz == 0
            or self.outer_source_embedding is None
            or self.outer_controller is None
            or self.outer_optimizer is None
        ):
            return uniform_weights, None, {"actor/outer_weight_mean": 1.0}

        adv_seq = (advantages * response_mask).sum(dim=-1) / response_mask.sum(dim=-1).clamp(min=1.0)
        adv_abs = adv_seq.detach().abs().to(torch.float32)
        seq_pg_detached = seq_pg_losses.detach().to(torch.float32)
        seq_pg_z = self._zscore_vector(seq_pg_detached)
        adv_abs_z = self._zscore_vector(adv_abs)

        if self.outer_use_meta_stats:
            pc_scores, sd_scores, meta_sample_metrics = self._compute_meta_sample_scores(
                model_inputs=model_inputs,
                response_mask=response_mask,
                source_id=source_id,
                seq_repr=seq_repr,
            )
            pc_z = self._zscore_vector(pc_scores.to(torch.float32))
            sd_z = self._zscore_vector(sd_scores.to(torch.float32))
        else:
            pc_z = torch.zeros_like(seq_pg_z)
            sd_z = torch.zeros_like(seq_pg_z)
            meta_sample_metrics = {"actor/meta_pc_mean": 0.0, "actor/meta_sd_mean": 0.0}

        source_idx = torch.clamp(source_id, min=0, max=self.outer_max_sources - 1)
        source_embed = self.outer_source_embedding(source_idx)
        base_feat = torch.stack([seq_pg_z, adv_abs_z, pc_z, sd_z], dim=-1).to(dtype=source_embed.dtype)
        feat = torch.cat([base_feat, source_embed], dim=-1)
        logits = self.outer_controller(feat).squeeze(-1).to(torch.float32)

        tau = max(self.outer_temperature, 1e-6)
        sample_weights = torch.softmax(logits / tau, dim=0)
        if self.outer_weight_uniform_mix > 0:
            mix = float(np.clip(self.outer_weight_uniform_mix, 0.0, 1.0))
            sample_weights = (1.0 - mix) * sample_weights + mix * uniform_weights

        # Clamp as multipliers around uniform weight (mean multiplier ~= 1).
        sample_multipliers = torch.clamp(
            sample_weights * float(bsz),
            min=self.outer_weight_min,
            max=self.outer_weight_max,
        )
        sample_weights = sample_multipliers / sample_multipliers.sum().clamp(min=1e-8)

        query_mask = self._compute_query_mask_by_source(source_id)
        query_weights = sample_weights[query_mask]
        query_weights = query_weights / query_weights.sum().clamp(min=1e-8)

        # Outer utility encourages emphasizing hard samples while discouraging domain-ambiguous ones.
        utility = (
            self.outer_meta_hard_coef * seq_pg_z
            - self.outer_meta_pc_coef * pc_z
            - self.outer_meta_sd_coef * sd_z
        ).detach()
        query_utility = utility[query_mask]
        utility_term = -(query_weights * query_utility).sum()
        entropy_term = -(query_weights * torch.log(query_weights.clamp(min=1e-8))).sum()
        controller_loss = self.outer_meta_loss_coef * utility_term - self.outer_meta_entropy_coef * entropy_term

        metrics = {
            "actor/outer_weight_mean": sample_multipliers.detach().mean().item(),
            "actor/outer_weight_min": sample_multipliers.detach().min().item(),
            "actor/outer_weight_max": sample_multipliers.detach().max().item(),
            "actor/outer_query_ratio": query_mask.to(torch.float32).mean().item(),
            "actor/outer_utility_mean": query_utility.mean().item() if query_utility.numel() > 0 else 0.0,
            "actor/outer_entropy": entropy_term.detach().item(),
        }
        metrics.update(meta_sample_metrics)
        return sample_weights, controller_loss, metrics

    def _compute_meta_gradient_sample_weights_from_stats(
        self,
        source_id: torch.Tensor,
        seq_pg_losses: torch.Tensor,
        adv_abs: torch.Tensor,
        pc_scores: torch.Tensor,
        sd_scores: torch.Tensor,
        seq_repr: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, float]]:
        """Compute sample-wise weights and ConML-guided outer objective from detached batch statistics."""
        bsz = source_id.size(0)
        device = source_id.device
        uniform_weights = torch.full((bsz,), 1.0 / max(bsz, 1), device=device, dtype=torch.float32)

        if (
            bsz == 0
            or self.outer_source_embedding is None
            or self.outer_controller is None
            or self.outer_optimizer is None
        ):
            return uniform_weights, None, {"actor/outer_weight_mean": 1.0}

        seq_pg_detached = seq_pg_losses.detach().to(torch.float32)
        adv_abs_detached = adv_abs.detach().to(torch.float32)
        pc_detached = pc_scores.detach().to(torch.float32)
        sd_detached = sd_scores.detach().to(torch.float32)

        seq_pg_z = self._zscore_vector(seq_pg_detached)
        adv_abs_z = self._zscore_vector(adv_abs_detached)
        pc_hard_z = self._zscore_vector(1.0 - pc_detached)
        sd_hard_z = self._zscore_vector(-sd_detached)

        source_idx = torch.clamp(source_id, min=0, max=self.outer_max_sources - 1)
        source_embed = self.outer_source_embedding(source_idx)
        base_feat = torch.stack([seq_pg_z, adv_abs_z, pc_hard_z, sd_hard_z], dim=-1).to(dtype=source_embed.dtype)
        feat = torch.cat([base_feat, source_embed], dim=-1)
        logits = self.outer_controller(feat).squeeze(-1).to(torch.float32)

        tau = max(self.outer_temperature, 1e-6)
        sample_weights = torch.softmax(logits / tau, dim=0)
        if self.outer_weight_uniform_mix > 0:
            mix = float(np.clip(self.outer_weight_uniform_mix, 0.0, 1.0))
            sample_weights = (1.0 - mix) * sample_weights + mix * uniform_weights

        sample_multipliers = torch.clamp(
            sample_weights * float(bsz),
            min=self.outer_weight_min,
            max=self.outer_weight_max,
        )
        sample_weights = sample_multipliers / sample_multipliers.sum().clamp(min=1e-8)

        query_mask = self._compute_query_mask_by_source(source_id)
        if not query_mask.any():
            query_mask = torch.ones_like(source_id, dtype=torch.bool)
        query_weights = sample_weights[query_mask]
        query_weights = query_weights / query_weights.sum().clamp(min=1e-8)

        # ConML-guided hardness objective: emphasize high pg_loss, low prototype consistency, low source discrimination.
        utility = (
            self.outer_conml_rl_coef * seq_pg_z
            + self.outer_conml_in_coef * pc_hard_z
            + self.outer_conml_out_coef * sd_hard_z
        )
        query_utility = utility[query_mask]
        utility_term = -(query_weights * query_utility).sum()

        # Cross-source balance on query split: avoid collapsing all weight into one source.
        query_source = source_id[query_mask]
        query_seq_pg = seq_pg_detached[query_mask]
        source_losses: list[torch.Tensor] = []
        for sid_tensor in torch.unique(query_source):
            sid_mask = query_source == sid_tensor
            sid_w = query_weights[sid_mask]
            if sid_w.numel() == 0:
                continue
            sid_w = sid_w / sid_w.sum().clamp(min=1e-8)
            sid_loss = (sid_w * query_seq_pg[sid_mask]).sum()
            source_losses.append(sid_loss)
        if len(source_losses) >= 2:
            balance_term = torch.stack(source_losses).var(unbiased=False)
        else:
            balance_term = utility_term.new_zeros(())

        # Pairwise source-prototype coupling on query split (higher means more coupled / less discriminative).
        coupling_term = utility_term.new_zeros(())
        if seq_repr is not None and query_mask.any():
            repr_detached = F.normalize(seq_repr.detach().to(torch.float32), p=2, dim=-1)
            query_repr = repr_detached[query_mask]
            proto_list: list[torch.Tensor] = []
            for sid_tensor in torch.unique(query_source):
                sid_mask = query_source == sid_tensor
                sid_w = query_weights[sid_mask]
                if sid_w.numel() == 0:
                    continue
                sid_w = sid_w / sid_w.sum().clamp(min=1e-8)
                proto = (sid_w.unsqueeze(-1) * query_repr[sid_mask]).sum(dim=0)
                proto_list.append(F.normalize(proto, p=2, dim=-1))
            if len(proto_list) >= 2:
                proto_mat = torch.stack(proto_list, dim=0)
                sim = torch.matmul(proto_mat, proto_mat.transpose(0, 1))
                n_src = proto_mat.size(0)
                off_diag_sum = sim.sum() - torch.diagonal(sim, 0).sum()
                coupling_term = off_diag_sum / max(n_src * (n_src - 1), 1)

        entropy_term = -(query_weights * torch.log(query_weights.clamp(min=1e-8))).sum()
        controller_loss = self.outer_meta_loss_coef * (
            utility_term + self.outer_conml_out_coef * coupling_term + self.outer_conml_bal_coef * balance_term
        ) - self.outer_conml_entropy_coef * entropy_term

        metrics = {
            "actor/outer_weight_mean": sample_multipliers.detach().mean().item(),
            "actor/outer_weight_min": sample_multipliers.detach().min().item(),
            "actor/outer_weight_max": sample_multipliers.detach().max().item(),
            "actor/outer_query_ratio": query_mask.to(torch.float32).mean().item(),
            "actor/outer_utility_mean": query_utility.detach().mean().item() if query_utility.numel() > 0 else 0.0,
            "actor/outer_balance_var": balance_term.detach().item(),
            "actor/outer_proto_coupling": coupling_term.detach().item(),
            "actor/outer_entropy": entropy_term.detach().item(),
            "actor/outer_num_weights": float(bsz),
            "actor/outer_num_query_sources": float(torch.unique(query_source).numel()) if query_source.numel() > 0 else 0.0,
        }
        return sample_weights, controller_loss, metrics

    def _build_outer_meta_mini_batch_plan(
        self,
        micro_batches: list[DataProto],
        temperature: float,
        on_policy: bool,
        loss_mode: str,
    ) -> dict | None:
        """Prepare logical-batch sample weights and one outer objective for ConML-guided meta-gradient."""
        if not micro_batches:
            return None
        if (
            self.outer_source_embedding is None
            or self.outer_controller is None
            or self.outer_optimizer is None
        ):
            return None

        source_chunks: list[torch.Tensor] = []
        seq_pg_chunks: list[torch.Tensor] = []
        adv_abs_chunks: list[torch.Tensor] = []
        repr_chunks: list[torch.Tensor] = []
        offsets: list[tuple[int, int]] = []
        start = 0

        with torch.no_grad():
            for micro_batch in micro_batches:
                micro_batch_device = micro_batch.to(get_device_id())
                model_inputs = {**micro_batch_device.batch, **micro_batch_device.non_tensor_batch}
                if "source_id" not in model_inputs:
                    return None
                source_id = model_inputs["source_id"].to(dtype=torch.long)
                response_mask = model_inputs["response_mask"]
                advantages = model_inputs["advantages"]

                _, log_prob = self._forward_micro_batch(
                    model_inputs,
                    temperature=temperature,
                    calculate_entropy=False,
                )

                if hasattr(self.config, "use_rollout_log_probs") and self.config.use_rollout_log_probs:
                    old_log_prob = model_inputs["old_log_probs"]
                else:
                    old_log_prob = log_prob.detach() if on_policy else model_inputs["old_log_probs"]

                rollout_is_weights = model_inputs.get("rollout_is_weights", None)
                pg_token_losses = self._compute_token_pg_losses(
                    loss_mode=loss_mode,
                    old_log_prob=old_log_prob,
                    log_prob=log_prob,
                    advantages=advantages,
                    response_mask=response_mask,
                    rollout_is_weights=rollout_is_weights,
                )
                if pg_token_losses is None:
                    return None

                seq_pg = self._compute_seq_token_mean_losses(pg_token_losses, response_mask).to(torch.float32).detach()
                adv_abs = (
                    (advantages * response_mask).sum(dim=-1) / response_mask.sum(dim=-1).clamp(min=1.0)
                ).abs().to(torch.float32).detach()

                if self.outer_use_meta_stats:
                    if self.meta_repr_type == "log_prob":
                        seq_repr = self._compute_sequence_repr_from_log_prob(
                            log_prob=log_prob,
                            response_mask=response_mask,
                        ).detach()
                    else:
                        seq_repr = self._compute_sequence_repr(
                            model_inputs=model_inputs,
                            response_mask=response_mask,
                        ).detach()
                    repr_chunks.append(seq_repr.to(torch.float32))

                bsz = source_id.numel()
                offsets.append((start, start + bsz))
                start += bsz
                source_chunks.append(source_id.detach())
                seq_pg_chunks.append(seq_pg)
                adv_abs_chunks.append(adv_abs)

        if not source_chunks:
            return None

        source_all = torch.cat(source_chunks, dim=0)
        seq_pg_all = torch.cat(seq_pg_chunks, dim=0)
        adv_abs_all = torch.cat(adv_abs_chunks, dim=0)

        if self.outer_use_meta_stats and repr_chunks:
            seq_repr_all = torch.cat(repr_chunks, dim=0)
            pc_scores, sd_scores, meta_metrics = self._compute_meta_sample_scores_from_repr(
                seq_repr=seq_repr_all,
                source_id=source_all,
                update_proto_bank=True,
            )
        else:
            seq_repr_all = None
            pc_scores = torch.zeros_like(seq_pg_all)
            sd_scores = torch.zeros_like(seq_pg_all)
            meta_metrics = {"actor/meta_pc_mean": 0.0, "actor/meta_sd_mean": 0.0}

        sample_weights_all, controller_loss, outer_metrics = self._compute_meta_gradient_sample_weights_from_stats(
            source_id=source_all,
            seq_pg_losses=seq_pg_all,
            adv_abs=adv_abs_all,
            pc_scores=pc_scores,
            sd_scores=sd_scores,
            seq_repr=seq_repr_all,
        )

        sample_weight_splits = [sample_weights_all[s:e] for s, e in offsets]
        all_metrics = {}
        all_metrics.update(meta_metrics)
        all_metrics.update(outer_metrics)
        return {
            "sample_weight_splits": sample_weight_splits,
            "controller_loss": controller_loss,
            "metrics": all_metrics,
        }

    def _compute_outer_pg_weight(
        self,
        source_id: torch.Tensor | None,
        advantages: torch.Tensor,
        response_mask: torch.Tensor,
        meta_metrics: dict[str, float] | None = None,
    ) -> tuple[float, dict[str, float]]:
        """Compute one outer-loop weight to scale pg_loss for current micro-batch."""
        if (not self.outer_enable) or (source_id is None) or (source_id.numel() == 0):
            return 1.0, {"actor/outer_pg_weight": 1.0}

        # Sequence-level advantage signal for outer statistics.
        adv_seq = (advantages * response_mask).sum(dim=-1) / response_mask.sum(dim=-1).clamp(min=1.0)
        adv_seq = adv_seq.detach()

        source_ce = float((meta_metrics or {}).get("actor/meta_source_ce", 0.0))
        proto_mse = float((meta_metrics or {}).get("actor/meta_proto_mse", 0.0))
        zero_thr = max(self.outer_zero_adv_threshold, 0.0)

        unique_sources = torch.unique(source_id)
        for sid_tensor in unique_sources:
            sid = int(sid_tensor.item())
            sid_mask = source_id == sid_tensor
            sid_adv = adv_seq[sid_mask]
            if sid_adv.numel() == 0:
                continue

            zero_ratio = (sid_adv.abs() < zero_thr).to(torch.float32).mean().item()
            curr_signal = sid_adv.abs().mean().item()
            prev_signal = self._outer_source_signal_ema.get(sid, curr_signal)
            forget_score = max(0.0, prev_signal - curr_signal)
            self._outer_source_signal_ema[sid] = self.outer_ema * prev_signal + (1.0 - self.outer_ema) * curr_signal

            z = (
                self.outer_source_coef * source_ce
                + self.outer_proto_coef * proto_mse
                + self.outer_zero_coef * zero_ratio
                + self.outer_forget_coef * forget_score
            )
            prev_logit = self._outer_source_logits.get(sid, z)
            self._outer_source_logits[sid] = self.outer_ema * prev_logit + (1.0 - self.outer_ema) * z

        if not self._outer_source_logits:
            return 1.0, {"actor/outer_pg_weight": 1.0}

        # Normalize across all seen sources so grouped-by-source batches still get non-trivial scaling.
        all_sid = sorted(self._outer_source_logits.keys())
        logits = torch.as_tensor([self._outer_source_logits[s] for s in all_sid], device=adv_seq.device, dtype=torch.float32)
        tau = max(self.outer_temperature, 1e-6)
        src_weights = torch.softmax(logits / tau, dim=0) * float(len(all_sid))  # mean ~ 1
        sid2weight = {sid: float(w.item()) for sid, w in zip(all_sid, src_weights)}

        sample_weights = torch.as_tensor(
            [sid2weight.get(int(s.item()), 1.0) for s in source_id],
            device=adv_seq.device,
            dtype=torch.float32,
        )
        outer_weight = float(sample_weights.mean().item())
        outer_weight = float(np.clip(outer_weight, self.outer_weight_min, self.outer_weight_max))

        outer_metrics = {
            "actor/outer_pg_weight": outer_weight,
            "actor/outer_source_ce": source_ce,
            "actor/outer_proto_mse": proto_mse,
            "actor/outer_zero_ratio": float((adv_seq.abs() < zero_thr).to(torch.float32).mean().item()),
            "actor/outer_num_sources_seen": float(len(all_sid)),
        }
        return outer_weight, outer_metrics

    def _gradient_mcpo_case_probe_due(self) -> bool:
        if (
            not self.gradient_mcpo_case_logging
            or self.tokenizer is None
            or self.gradient_mcpo_polarity_mode != "signed"
        ):
            return False
        if self._gradient_mcpo_update_step % self.gradient_mcpo_case_log_interval != 0:
            return False
        if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
            return False
        if self._gradient_mcpo_case_last_step == self._gradient_mcpo_update_step:
            return False
        return True

    def _gradient_mcpo_decode(
        self,
        token_ids: torch.Tensor | Sequence[int] | None,
        *,
        keep_tail: bool = False,
    ) -> str:
        if token_ids is None:
            return ""
        if isinstance(token_ids, torch.Tensor):
            if token_ids.numel() == 0:
                return ""
            values = token_ids.detach().to(device="cpu", dtype=torch.long).tolist()
        else:
            values = list(token_ids)
        text = self.tokenizer.decode(values, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        text = text.replace("\x00", "").strip()
        limit = self.gradient_mcpo_case_max_chars
        if len(text) > limit:
            if keep_tail:
                text = "..." + text[-limit:]
            else:
                text = text[:limit] + "..."
        return text

    def _gradient_mcpo_marked_context(
        self,
        record: GradientMCPORecord,
        start: int,
        end: int,
    ) -> str:
        token_ids = record.response_token_ids
        if token_ids is None or token_ids.numel() == 0:
            return ""
        total = int(token_ids.numel())
        start = min(max(int(start), 0), total)
        end = min(max(int(end), start), total)
        window = self.gradient_mcpo_case_context_tokens
        left = max(0, start - window)
        right = min(total, end + window)
        before = self._gradient_mcpo_decode(token_ids[left:start])
        segment = self._gradient_mcpo_decode(token_ids[start:end])
        after = self._gradient_mcpo_decode(token_ids[end:right])
        return f"{before} **{segment}** {after}".strip()

    def _gradient_mcpo_offer_case(
        self,
        cases: list[dict[str, Any]],
        case: dict[str, Any],
    ) -> None:
        """Keep only the strongest bounded cases in each scope/polarity bucket."""
        matching = [
            index
            for index, existing in enumerate(cases)
            if (existing["scope"], existing["polarity"]) == (case["scope"], case["polarity"])
        ]
        limit = self.gradient_mcpo_case_examples_per_bucket
        if len(matching) < limit:
            cases.append(case)
            return
        if case["polarity"] == "supportive":
            replace = min(matching, key=lambda index: cases[index]["score"])
            better = case["score"] > cases[replace]["score"]
        else:
            replace = max(matching, key=lambda index: cases[index]["score"])
            better = case["score"] < cases[replace]["score"]
        if better:
            cases[replace] = case

    def _emit_gradient_mcpo_token_triplet(self, cases: list[dict[str, Any]]) -> int:
        """Log one cross-domain target with a positive and a negative source."""
        grouped: dict[tuple[int, int], dict[str, list[dict[str, Any]]]] = {}
        for case in cases:
            if case["scope"] != "cross":
                continue
            key = (case["target_record"].uid, case["target_index"])
            grouped.setdefault(key, {"supportive": [], "competing": []})[case["polarity"]].append(case)
        triples = [
            (positive, negative)
            for polarities in grouped.values()
            for positive in polarities["supportive"]
            for negative in polarities["competing"]
        ]
        if not triples:
            return 0
        positive, negative = max(
            triples,
            key=lambda pair: abs(pair[0]["score"]) + abs(pair[1]["score"]),
        )
        target = positive["target_record"]
        target_index = positive["target_index"]
        target_factors = target.probe_token_factors[target_index]
        mode = positive["score_mode"]
        domains = ("Math", "Code", "Safety", "Science", "ToolUse")
        payload: dict[str, Any] = {
            "step": int(self._gradient_mcpo_update_step),
            "scope": "cross-domain",
            "score_mode": mode,
            "proxy_type": "GRPO-weighted output-gradient TensorSketch",
            "target_domain": domains[target.source_id],
            "target_prompt_uid": target.prompt_uid,
            "target_segment_index": int(target_index),
        }
        start = int(target.boundaries[target_index].item())
        end = int(target.boundaries[target_index + 1].item())
        payload["target_token_ids"] = target.response_token_ids[start:end].tolist()
        for label, case in (("positive", positive), ("negative", negative)):
            source = case["source_record"]
            index = case["source_index"]
            source_start = int(source.boundaries[index].item())
            source_end = int(source.boundaries[index + 1].item())
            target_values, source_values, reconstructed = token_pair_attributions(
                target_factors,
                source.probe_token_factors[index],
                score_mode=mode,
            )
            payload[f"{label}_source_domain"] = domains[source.source_id]
            payload[f"{label}_source_prompt_uid"] = source.prompt_uid
            payload[f"{label}_source_segment_index"] = int(index)
            payload[f"{label}_source_age"] = max(0, int(self._gradient_mcpo_update_step - source.step))
            payload[f"{label}_score"] = float(case["score"])
            payload[f"{label}_reconstructed_score"] = float(reconstructed.item())
            payload[f"{label}_target_token_contributions"] = target_values.tolist()
            payload[f"{label}_source_token_contributions"] = source_values.tolist()
            payload[f"{label}_source_token_ids"] = source.response_token_ids[source_start:source_end].tolist()
        print("[MCPO_TOKEN_TRIPLET] " + json.dumps(payload, ensure_ascii=False), flush=True)
        return 1

    def _emit_gradient_mcpo_cases(self, cases: list[dict[str, Any]]) -> int:
        if not cases:
            return 0
        domain_names = ("Math", "Code", "Safety", "Science", "ToolUse")
        selected: list[dict[str, Any]] = []
        limit = self.gradient_mcpo_case_examples_per_bucket
        for scope in ("cross", "in"):
            for polarity in ("supportive", "competing"):
                bucket = [
                    case for case in cases
                    if case["scope"] == scope and case["polarity"] == polarity
                ]
                bucket.sort(key=lambda case: case["score"], reverse=polarity == "supportive")
                selected.extend(bucket[:limit])

        emitted = 0
        for case in selected:
            target = case["target_record"]
            source = case["source_record"]
            target_index = int(case["target_index"])
            source_index = int(case["source_index"])
            target_bounds = target.boundaries.detach().to(device="cpu", dtype=torch.long)
            source_bounds = source.boundaries.detach().to(device="cpu", dtype=torch.long)
            if target_index + 1 >= target_bounds.numel() or source_index + 1 >= source_bounds.numel():
                continue
            target_start, target_end = (
                int(target_bounds[target_index].item()),
                int(target_bounds[target_index + 1].item()),
            )
            source_start, source_end = (
                int(source_bounds[source_index].item()),
                int(source_bounds[source_index + 1].item()),
            )
            if min(target_start, target_end, source_start, source_end) < 0:
                continue
            target_domain = int(target.source_id)
            source_domain = int(source.source_id)
            payload = {
                "step": int(self._gradient_mcpo_update_step),
                "scope": "cross-domain" if case["scope"] == "cross" else "in-domain",
                "polarity": case["polarity"],
                "proxy_score": float(case["score"]),
                "raw_proxy_score": float(case.get("raw_score", case["score"])),
                "score_mode": str(case.get("score_mode", "raw")),
                "proxy_type": (
                    "exact_sparse_readout_gradient"
                    if target.readout_rows is not None
                    else "detached_norm_cosine_output_gradient_tensorsketch"
                    if case.get("score_mode") == "cosine"
                    else "signed_output_gradient_tensorsketch"
                ),
                "target_domain": domain_names[target_domain] if target_domain in range(5) else str(target_domain),
                "source_domain": domain_names[source_domain] if source_domain in range(5) else str(source_domain),
                "target_prompt_uid": target.prompt_uid,
                "source_prompt_uid": source.prompt_uid,
                "same_prompt": bool(target.prompt_uid == source.prompt_uid),
                "source_age": max(0, int(self._gradient_mcpo_update_step - source.step)),
                "target_advantage": float(target.response_advantage),
                "source_advantage": float(source.response_advantage),
                "target_segment_index": target_index,
                "source_segment_index": source_index,
                "target_segment_tokens": int(target_end - target_start),
                "source_segment_tokens": int(source_end - source_start),
                "target_prompt": self._gradient_mcpo_decode(target.prompt_token_ids, keep_tail=True),
                "source_prompt": self._gradient_mcpo_decode(source.prompt_token_ids, keep_tail=True),
                "target_segment": self._gradient_mcpo_decode(
                    target.response_token_ids[target_start:target_end]
                    if target.response_token_ids is not None else None
                ),
                "source_segment": self._gradient_mcpo_decode(
                    source.response_token_ids[source_start:source_end]
                    if source.response_token_ids is not None else None
                ),
                "target_context": self._gradient_mcpo_marked_context(target, target_start, target_end),
                "source_context": self._gradient_mcpo_marked_context(source, source_start, source_end),
            }
            print("[MCPO_SEGMENT_CASE] " + json.dumps(payload, ensure_ascii=False), flush=True)
            emitted += 1
        return emitted

    def _build_gradient_mcpo_token_sketch(
        self,
        logits: torch.Tensor,
        hidden: torch.Tensor,
        labels: torch.Tensor,
        label_log_probs: torch.Tensor,
        *,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor | SparseReadoutTokens, torch.Tensor]:
        """Build token gradient factors and optionally time their construction."""

        profile = bool(self.gradient_mcpo_profile and logits.is_cuda)
        self._gradient_mcpo_last_sketch_ms = 0.0
        self._gradient_mcpo_last_sketch_memory_mb = 0.0
        if profile:
            torch.cuda.synchronize(logits.device)
            memory_before = torch.cuda.memory_allocated(logits.device)
            start = time.perf_counter()
        if getattr(self, "gradient_mcpo_interaction", "sgs") == "exact_readout":
            ids, residuals, retained_mass = sparse_output_residuals(
                logits, labels, label_log_probs, residual_topk=self.gradient_mcpo_residual_topk,
            )
            sketches = SparseReadoutTokens(hidden if temperature == 1.0 else hidden.float() / temperature, ids, residuals)
        elif self.gradient_mcpo_usage == "gate":
            # Scores are measurement-only in gate mode: build sketches without a
            # grad graph so no path from relations back into the policy exists.
            with torch.no_grad():
                sketches, retained_mass = tensor_sketch_output_gradient_tokens(
                    logits,
                    hidden,
                    labels,
                    label_log_probs,
                    residual_topk=self.gradient_mcpo_residual_topk,
                    sketch_dim=self.gradient_mcpo_sketch_dim,
                    seed=self.gradient_mcpo_sketch_seed,
                )
        else:
            sketches, retained_mass = tensor_sketch_output_gradient_tokens(
                logits,
                hidden,
                labels,
                label_log_probs,
                residual_topk=self.gradient_mcpo_residual_topk,
                sketch_dim=self.gradient_mcpo_sketch_dim,
                seed=self.gradient_mcpo_sketch_seed,
            )
        if profile:
            torch.cuda.synchronize(logits.device)
            self._gradient_mcpo_last_sketch_ms = float((time.perf_counter() - start) * 1000.0)
            memory_after = torch.cuda.memory_allocated(logits.device)
            self._gradient_mcpo_last_sketch_memory_mb = float(
                max(0, memory_after - memory_before) / (1024**2)
            )
        return sketches, retained_mass

    def _forward_micro_batch(
        self,
        micro_batch,
        temperature,
        calculate_entropy=False,
        return_mdc_last_token_repr: bool = False,
        return_atomic_mcpo_topk: bool = False,
        return_gradient_mcpo_factors: bool = False,
        capture_gradient_mcpo_probe: bool = False,
    ):
        """
        Returns:
            entropy: # (bs, response_len)
            log_probs: # (bs, response_len)
        """
        response_length = micro_batch["responses"].size(-1)
        multi_modal_inputs = {}
        if "multi_modal_inputs" in micro_batch.keys():
            from verl.utils.model import extract_multi_modal_inputs

            multi_modal_inputs = extract_multi_modal_inputs(micro_batch["multi_modal_inputs"])

        mdc_last_token_repr = None
        atomic_mcpo_topk_ids = None
        atomic_mcpo_topk_logits = None
        gradient_mcpo_token_sketch = None
        gradient_mcpo_retained_mass = None
        with torch.autocast(device_type=self.device_name, dtype=self.param_dtype):
            input_ids = micro_batch["input_ids"]
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch["attention_mask"]
            position_ids = micro_batch["position_ids"]
            entropy = None
            if position_ids.dim() == 3:  # qwen2vl mrope
                position_ids = position_ids.transpose(0, 1)  # (bsz, 4, seqlen) -> (4, bsz, seqlen)

            if self.use_remove_padding:
                input_ids_rmpad, indices, cu_seqlens, *_ = unpad_input(
                    input_ids.unsqueeze(-1), attention_mask
                )  # input_ids_rmpad (total_nnz, ...)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

                # unpad the position_ids to align the rotary
                if position_ids.dim() == 3:
                    position_ids_rmpad = (
                        index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices)
                        .transpose(0, 1)
                        .unsqueeze(1)
                    )  # (4, bsz, seqlen) -> (4, 1, bsz * seqlen)
                else:
                    position_ids_rmpad = index_first_axis(
                        rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices
                    ).transpose(0, 1)

                is_mask_all_zero = attention_mask.sum() == 0
                if is_mask_all_zero:
                    input_ids_rmpad = torch.zeros(
                        (1, self.ulysses_sequence_parallel_size),
                        device=input_ids.device,
                        dtype=input_ids.dtype,
                    )
                    if position_ids.dim() == 3:
                        position_ids_rmpad = torch.zeros(
                            (position_ids.shape[0], 1, self.ulysses_sequence_parallel_size),
                            device=position_ids.device,
                            dtype=position_ids.dtype,
                        )
                    else:
                        position_ids_rmpad = torch.zeros(
                            (1, self.ulysses_sequence_parallel_size),
                            device=position_ids.device,
                            dtype=position_ids.dtype,
                        )

                if "image_bound" in multi_modal_inputs:
                    from verl.utils.dataset.vision_utils import process_multi_modal_inputs_for_minicpmo

                    multi_modal_inputs = process_multi_modal_inputs_for_minicpmo(
                        input_ids, attention_mask, position_ids, cu_seqlens, multi_modal_inputs
                    )

                # for compute the log_prob
                input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)  # (1, total_nnz)

                # pad and slice the inputs if sp > 1
                if self.use_ulysses_sp:
                    is_vlm_model = hasattr(
                        getattr(self.actor_module, "module", self.actor_module).config, "vision_config"
                    )
                    if is_vlm_model:
                        # vlm model's inputs will be sliced after embedding
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    else:
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(
                        input_ids_rmpad_rolled,
                        position_ids_rmpad=None,
                        sp_size=self.ulysses_sequence_parallel_size,
                    )

                input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)  # ((total_nnz / sp) + pad)

                gradient_mcpo_predictor_mask = None
                gradient_mcpo_indices = indices
                if return_gradient_mcpo_factors:
                    flat_positions = torch.remainder(indices, seqlen)
                    gradient_mcpo_predictor_mask = (
                        flat_positions.ge(seqlen - response_length - 1)
                        & flat_positions.lt(seqlen - 1)
                    )
                    gradient_mcpo_indices = indices[gradient_mcpo_predictor_mask]

                # only pass input_ids and position_ids to enable flash_attn_varlen
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                    extra_args["return_dict"] = True
                elif return_mdc_last_token_repr:
                    extra_args["output_hidden_states"] = True

                gradient_hidden_capture = {}
                gradient_hidden_hook = None
                gradient_lm_head_hook = None
                is_semantic_mcpo = (
                    return_gradient_mcpo_factors
                    and not self.use_fused_kernels
                    and getattr(self, "gradient_mcpo_interaction", "sgs") == "semantic_gradient"
                )
                if return_gradient_mcpo_factors and not self.use_fused_kernels:
                    hook_module = self._get_repr_hook_module("last_layer")

                    def _capture_gradient_hidden(_module, _inputs, hook_output):
                        hidden = hook_output[0] if isinstance(hook_output, tuple) else hook_output
                        if isinstance(hidden, DTensor):
                            hidden = hidden.to_local()
                            if hasattr(hidden, "wait"):
                                hidden = hidden.wait()
                        gradient_hidden_capture["hidden"] = hidden
                        if is_semantic_mcpo:
                            pre_norm = _inputs[0] if isinstance(_inputs, tuple) and len(_inputs) > 0 else _inputs
                            if isinstance(pre_norm, DTensor):
                                pre_norm = pre_norm.to_local()
                                if hasattr(pre_norm, "wait"):
                                    pre_norm = pre_norm.wait()
                            gradient_hidden_capture["normed_hidden"] = compute_normed_hidden(
                                _module, pre_norm, hidden
                            )

                    gradient_hidden_hook = hook_module.register_forward_hook(_capture_gradient_hidden)

                    if is_semantic_mcpo:
                        root_mod = getattr(self.actor_module, "module", self.actor_module)
                        lm_head_mod = getattr(root_mod, "lm_head", None)
                        if lm_head_mod is None and hasattr(root_mod, "get_output_embeddings"):
                            lm_head_mod = root_mod.get_output_embeddings()
                        if lm_head_mod is None or not hasattr(lm_head_mod, "weight"):
                            gradient_hidden_hook.remove()
                            raise RuntimeError("semantic_gradient MCPO requires lm_head.weight")

                        def _capture_lm_head_semantic(_module, _inputs, hook_output):
                            profile = bool(self.gradient_mcpo_profile and input_ids_rmpad.is_cuda)
                            self._gradient_mcpo_last_sketch_ms = 0.0
                            self._gradient_mcpo_last_sketch_memory_mb = 0.0
                            if profile:
                                torch.cuda.synchronize(input_ids_rmpad.device)
                                mem_before = torch.cuda.memory_allocated(input_ids_rmpad.device)
                                t0 = time.perf_counter()
                            logits_out = hook_output[0] if isinstance(hook_output, tuple) else hook_output
                            if isinstance(logits_out, DTensor):
                                logits_out = logits_out.to_local()
                                if hasattr(logits_out, "wait"):
                                    logits_out = logits_out.wait()
                            weight = _module.weight
                            if isinstance(weight, DTensor):
                                weight = weight.full_tensor()
                            logits_2d = logits_out.squeeze(0) if logits_out.ndim == 3 else logits_out
                            if (
                                is_mask_all_zero
                                or gradient_mcpo_predictor_mask is None
                                or not bool(gradient_mcpo_predictor_mask.any())
                            ):
                                delta_u = logits_2d.new_zeros((0, weight.size(-1)), dtype=weight.dtype)
                                mass_u = logits_2d.new_zeros((0,), dtype=torch.float32)
                            else:
                                delta_u, mass_u = semantic_pre_readout_gradient_unit(
                                    logits_2d[gradient_mcpo_predictor_mask],
                                    input_ids_rmpad_rolled[gradient_mcpo_predictor_mask],
                                    weight,
                                    temperature=temperature,
                                    residual_topk=self.gradient_mcpo_residual_topk,
                                )
                            gradient_hidden_capture["delta_unit"] = delta_u
                            gradient_hidden_capture["retained_mass"] = mass_u
                            if profile:
                                torch.cuda.synchronize(input_ids_rmpad.device)
                                self._gradient_mcpo_last_sketch_ms = float((time.perf_counter() - t0) * 1000.0)
                                mem_after = torch.cuda.memory_allocated(input_ids_rmpad.device)
                                self._gradient_mcpo_last_sketch_memory_mb = float(
                                    max(0, mem_after - mem_before) / (1024**2)
                                )

                        gradient_lm_head_hook = lm_head_mod.register_forward_hook(_capture_lm_head_semantic)

                try:
                    output = self.actor_module(
                        input_ids=input_ids_rmpad,
                        attention_mask=None,
                        position_ids=position_ids_rmpad,
                        **multi_modal_inputs,
                        use_cache=False,
                        **extra_args,
                    )  # prevent model thinks we are generating
                finally:
                    if gradient_hidden_hook is not None:
                        gradient_hidden_hook.remove()
                    if gradient_lm_head_hook is not None:
                        gradient_lm_head_hook.remove()

                if self.use_fused_kernels:
                    log_probs = output.log_probs.squeeze(0)  # (total_nnz,)
                    entropy_rmpad = output.entropy.squeeze(0)  # (total_nnz,)

                else:
                    logits_rmpad = output.logits.squeeze(0)  # (total_nnz, vocab_size)
                    logits_rmpad.div_(temperature)
                    if return_atomic_mcpo_topk:
                        atomic_width = min(self.atomic_mcpo_topk, logits_rmpad.size(-1))
                        atomic_mcpo_topk_logits, atomic_mcpo_topk_ids = torch.topk(
                            logits_rmpad, k=atomic_width, dim=-1
                        )

                    # if use_sp: ((total_nnz / sp) + pad) ; if not use_sp: (batch, seqlen)
                    inplace_backward = True
                    if calculate_entropy or return_atomic_mcpo_topk or return_gradient_mcpo_factors:
                        inplace_backward = False
                    log_probs = logprobs_from_logits(
                        logits=logits_rmpad,
                        labels=input_ids_rmpad_rolled,
                        inplace_backward=inplace_backward,
                    )

                    # compute entropy
                    if calculate_entropy:
                        if not self.config.entropy_checkpointing:
                            entropy_rmpad = self.compute_entropy_from_logits(logits_rmpad)  # ((total_nnz / sp) + pad)
                        else:
                            entropy_rmpad = torch.utils.checkpoint.checkpoint(
                                self.compute_entropy_from_logits, logits_rmpad
                            )
                    if return_mdc_last_token_repr or return_gradient_mcpo_factors:
                        hidden_rmpad = None
                        if return_gradient_mcpo_factors:
                            hidden_rmpad = gradient_hidden_capture.get("hidden", None)
                            if hidden_rmpad is not None:
                                hidden_rmpad = hidden_rmpad.squeeze(0)
                        if hidden_rmpad is None:
                            hidden_states = getattr(output, "hidden_states", None)
                            if hidden_states is not None and len(hidden_states) > 0:
                                hidden_rmpad = hidden_states[-1].squeeze(0)
                        if return_gradient_mcpo_factors and hidden_rmpad is None:
                            raise RuntimeError("MCPO could not capture the final-layer hidden states")
                        if self.use_ulysses_sp:
                            hidden_rmpad = gather_outputs_and_unpad(
                                hidden_rmpad,
                                gather_dim=0,
                                unpad_dim=0,
                                padding_size=pad_size,
                            )
                        if is_mask_all_zero:
                            hidden_rmpad = hidden_rmpad[:0]
                        if return_gradient_mcpo_factors:
                            if is_semantic_mcpo:
                                hidden_resp = hidden_rmpad[gradient_mcpo_predictor_mask]
                                delta_resp = gradient_hidden_capture["delta_unit"]
                                gradient_mcpo_token_sketch_rmpad = SemanticGradientTokens(
                                    hidden_resp, delta_resp
                                )
                                gradient_mcpo_retained_mass_rmpad = gradient_hidden_capture["retained_mass"]
                            elif gradient_mcpo_indices.numel() == 0 and (
                                getattr(self, "gradient_mcpo_interaction", "sgs") != "exact_readout"
                            ):
                                gradient_mcpo_token_sketch_rmpad = hidden_rmpad.new_zeros(
                                    (0, self.gradient_mcpo_sketch_dim), dtype=torch.float32
                                )
                                gradient_mcpo_retained_mass_rmpad = hidden_rmpad.new_zeros(
                                    (0,), dtype=torch.float32
                                )
                            else:
                                (
                                    gradient_mcpo_token_sketch_rmpad,
                                    gradient_mcpo_retained_mass_rmpad,
                                ) = self._build_gradient_mcpo_token_sketch(
                                    logits_rmpad[gradient_mcpo_predictor_mask],
                                    hidden_rmpad[gradient_mcpo_predictor_mask],
                                    input_ids_rmpad_rolled[gradient_mcpo_predictor_mask],
                                    log_probs[gradient_mcpo_predictor_mask],
                                    temperature=temperature,
                                )
                        if return_mdc_last_token_repr:
                            full_hidden = pad_input(
                                hidden_states=hidden_rmpad,
                                indices=indices,
                                batch=batch_size,
                                seqlen=seqlen,
                            )  # (bsz, seqlen, hidden)
                            resp_hidden = full_hidden[:, -response_length:, :]
                            valid_cnt = micro_batch["response_mask"].sum(dim=-1).to(dtype=torch.long).clamp(min=1)
                            last_idx = (valid_cnt - 1).view(-1, 1, 1)
                            mdc_last_token_repr = resp_hidden.gather(
                                dim=1,
                                index=last_idx.expand(-1, 1, resp_hidden.size(-1)),
                            ).squeeze(1)

                # gather log_prob if sp > 1
                if self.use_ulysses_sp:
                    # gather and unpad for the ulysses sp
                    log_probs = gather_outputs_and_unpad(
                        log_probs,
                        gather_dim=0,
                        unpad_dim=0,
                        padding_size=pad_size,
                    )
                    if calculate_entropy:
                        entropy_rmpad = gather_outputs_and_unpad(
                            entropy_rmpad,
                            gather_dim=0,
                            unpad_dim=0,
                            padding_size=pad_size,
                        )
                    if return_atomic_mcpo_topk:
                        atomic_mcpo_topk_logits = gather_outputs_and_unpad(
                            atomic_mcpo_topk_logits, gather_dim=0, unpad_dim=0, padding_size=pad_size
                        )
                        atomic_mcpo_topk_ids = gather_outputs_and_unpad(
                            atomic_mcpo_topk_ids, gather_dim=0, unpad_dim=0, padding_size=pad_size
                        )

                if is_mask_all_zero:
                    log_probs = log_probs[:0]
                    if calculate_entropy:
                        entropy_rmpad = entropy_rmpad[:0]
                    if return_atomic_mcpo_topk:
                        atomic_mcpo_topk_logits = atomic_mcpo_topk_logits[:0]
                        atomic_mcpo_topk_ids = atomic_mcpo_topk_ids[:0]

                # pad back to (bsz, seqlen)
                if calculate_entropy:
                    full_entropy = pad_input(
                        hidden_states=entropy_rmpad.unsqueeze(-1),
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                full_log_probs = pad_input(
                    hidden_states=log_probs.unsqueeze(-1),
                    indices=indices,
                    batch=batch_size,
                    seqlen=seqlen,
                )
                if return_atomic_mcpo_topk:
                    full_atomic_logits = pad_input(
                        hidden_states=atomic_mcpo_topk_logits, indices=indices, batch=batch_size, seqlen=seqlen
                    )
                    full_atomic_ids = pad_input(
                        hidden_states=atomic_mcpo_topk_ids, indices=indices, batch=batch_size, seqlen=seqlen
                    )
                if return_gradient_mcpo_factors:
                    def pad_response_factors(factors):
                        return pad_input(
                            hidden_states=factors, indices=gradient_mcpo_indices,
                            batch=batch_size, seqlen=seqlen,
                        )[:, -response_length - 1 : -1, :]

                    if isinstance(gradient_mcpo_token_sketch_rmpad, SemanticGradientTokens):
                        gradient_mcpo_token_sketch = SemanticGradientTokens(
                            pad_response_factors(gradient_mcpo_token_sketch_rmpad.hidden),
                            pad_response_factors(gradient_mcpo_token_sketch_rmpad.token_norm_grad_unit),
                        )
                    elif isinstance(gradient_mcpo_token_sketch_rmpad, SparseReadoutTokens):
                        gradient_mcpo_token_sketch = SparseReadoutTokens(
                            *(pad_response_factors(factors) for factors in gradient_mcpo_token_sketch_rmpad)
                        )
                    else:
                        gradient_mcpo_token_sketch = pad_response_factors(gradient_mcpo_token_sketch_rmpad)
                    full_gradient_mcpo_retained_mass = pad_input(
                        hidden_states=gradient_mcpo_retained_mass_rmpad.unsqueeze(-1),
                        indices=gradient_mcpo_indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )

                # only return response part:
                if calculate_entropy:
                    entropy = full_entropy.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)
                log_probs = full_log_probs.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)
                if return_atomic_mcpo_topk:
                    atomic_mcpo_topk_logits = full_atomic_logits[:, -response_length - 1 : -1, :]
                    atomic_mcpo_topk_ids = full_atomic_ids[:, -response_length - 1 : -1, :]
                if return_gradient_mcpo_factors:
                    gradient_mcpo_retained_mass = full_gradient_mcpo_retained_mass.squeeze(-1)[
                        :, -response_length - 1 : -1
                    ]

            else:  # not using rmpad and no ulysses sp
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                    extra_args["return_dict"] = True
                elif return_mdc_last_token_repr:
                    extra_args["output_hidden_states"] = True

                gradient_hidden_capture = {}
                gradient_hidden_hook = None
                gradient_lm_head_hook = None
                is_semantic_mcpo = (
                    return_gradient_mcpo_factors
                    and not self.use_fused_kernels
                    and getattr(self, "gradient_mcpo_interaction", "sgs") == "semantic_gradient"
                )
                if return_gradient_mcpo_factors and not self.use_fused_kernels:
                    hook_module = self._get_repr_hook_module("last_layer")

                    def _capture_gradient_hidden(_module, _inputs, hook_output):
                        hidden = hook_output[0] if isinstance(hook_output, tuple) else hook_output
                        if isinstance(hidden, DTensor):
                            hidden = hidden.to_local()
                            if hasattr(hidden, "wait"):
                                hidden = hidden.wait()
                        gradient_hidden_capture["hidden"] = hidden
                        if is_semantic_mcpo:
                            pre_norm = _inputs[0] if isinstance(_inputs, tuple) and len(_inputs) > 0 else _inputs
                            if isinstance(pre_norm, DTensor):
                                pre_norm = pre_norm.to_local()
                                if hasattr(pre_norm, "wait"):
                                    pre_norm = pre_norm.wait()
                            gradient_hidden_capture["normed_hidden"] = compute_normed_hidden(
                                _module, pre_norm, hidden
                            )

                    gradient_hidden_hook = hook_module.register_forward_hook(_capture_gradient_hidden)

                    if is_semantic_mcpo:
                        root_mod = getattr(self.actor_module, "module", self.actor_module)
                        lm_head_mod = getattr(root_mod, "lm_head", None)
                        if lm_head_mod is None and hasattr(root_mod, "get_output_embeddings"):
                            lm_head_mod = root_mod.get_output_embeddings()
                        if lm_head_mod is None or not hasattr(lm_head_mod, "weight"):
                            gradient_hidden_hook.remove()
                            raise RuntimeError("semantic_gradient MCPO requires lm_head.weight")

                        def _capture_lm_head_semantic(_module, _inputs, hook_output):
                            logits_out = hook_output[0] if isinstance(hook_output, tuple) else hook_output
                            if isinstance(logits_out, DTensor):
                                logits_out = logits_out.to_local()
                                if hasattr(logits_out, "wait"):
                                    logits_out = logits_out.wait()
                            weight = _module.weight
                            if isinstance(weight, DTensor):
                                weight = weight.full_tensor()
                            logits_resp = logits_out[:, -response_length - 1 : -1, :]
                            delta_u, mass_u = semantic_pre_readout_gradient_unit(
                                logits_resp,
                                micro_batch["responses"],
                                weight,
                                temperature=temperature,
                                residual_topk=self.gradient_mcpo_residual_topk,
                            )
                            gradient_hidden_capture["delta_unit"] = delta_u
                            gradient_hidden_capture["retained_mass"] = mass_u

                        gradient_lm_head_hook = lm_head_mod.register_forward_hook(_capture_lm_head_semantic)

                try:
                    output = self.actor_module(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        **multi_modal_inputs,
                        use_cache=False,
                        **extra_args,
                    )  # prevent model thinks we are generating
                finally:
                    if gradient_hidden_hook is not None:
                        gradient_hidden_hook.remove()
                    if gradient_lm_head_hook is not None:
                        gradient_lm_head_hook.remove()

                if self.use_fused_kernels:
                    log_probs = output.log_probs[:, -response_length - 1 : -1]
                    entropy = output.entropy[:, -response_length - 1 : -1]  # (bsz, response_length)

                else:
                    logits = output.logits

                    logits.div_(temperature)
                    logits = logits[:, -response_length - 1 : -1, :]  # (bsz, response_length, vocab_size)
                    if return_atomic_mcpo_topk:
                        atomic_width = min(self.atomic_mcpo_topk, logits.size(-1))
                        atomic_mcpo_topk_logits, atomic_mcpo_topk_ids = torch.topk(
                            logits, k=atomic_width, dim=-1
                        )
                    log_probs = logprobs_from_logits(logits, micro_batch["responses"])
                    if calculate_entropy:
                        if not self.config.entropy_checkpointing:
                            entropy = verl_F.entropy_from_logits(logits)  # (bsz, response_length)
                        else:
                            entropy = torch.utils.checkpoint.checkpoint(verl_F.entropy_from_logits, logits)
                    if return_mdc_last_token_repr or return_gradient_mcpo_factors:
                        full_hidden = None
                        if return_gradient_mcpo_factors:
                            full_hidden = gradient_hidden_capture.get("hidden", None)
                        if full_hidden is None:
                            hidden_states = getattr(output, "hidden_states", None)
                            if hidden_states is not None and len(hidden_states) > 0:
                                full_hidden = hidden_states[-1]
                        if return_gradient_mcpo_factors and full_hidden is None:
                            raise RuntimeError("MCPO could not capture the final-layer hidden states")
                        if full_hidden is not None:
                            if return_mdc_last_token_repr:
                                resp_hidden = full_hidden[:, -response_length:, :]
                                valid_cnt = micro_batch["response_mask"].sum(dim=-1).to(dtype=torch.long).clamp(min=1)
                                last_idx = (valid_cnt - 1).view(-1, 1, 1)
                                mdc_last_token_repr = resp_hidden.gather(
                                    dim=1,
                                    index=last_idx.expand(-1, 1, resp_hidden.size(-1)),
                                ).squeeze(1)
                            if return_gradient_mcpo_factors:
                                prediction_hidden = full_hidden[:, -response_length - 1 : -1, :]
                                if is_semantic_mcpo:
                                    delta_resp = gradient_hidden_capture["delta_unit"]
                                    gradient_mcpo_token_sketch = SemanticGradientTokens(
                                        prediction_hidden, delta_resp
                                    )
                                    gradient_mcpo_retained_mass = gradient_hidden_capture["retained_mass"]
                                else:
                                    (
                                        gradient_mcpo_token_sketch,
                                        gradient_mcpo_retained_mass,
                                    ) = self._build_gradient_mcpo_token_sketch(
                                        logits,
                                        prediction_hidden,
                                        micro_batch["responses"],
                                        log_probs,
                                        temperature=temperature,
                                    )

            if return_gradient_mcpo_factors:
                if capture_gradient_mcpo_probe:
                    self._gradient_mcpo_probe_hidden = gradient_hidden_capture.get("hidden")
                return entropy, log_probs, gradient_mcpo_token_sketch, gradient_mcpo_retained_mass
            if return_mdc_last_token_repr and return_atomic_mcpo_topk:
                return entropy, log_probs, mdc_last_token_repr, atomic_mcpo_topk_ids, atomic_mcpo_topk_logits
            if return_mdc_last_token_repr:
                return entropy, log_probs, mdc_last_token_repr
            if return_atomic_mcpo_topk:
                return entropy, log_probs, atomic_mcpo_topk_ids, atomic_mcpo_topk_logits
            return entropy, log_probs

    def _forward_micro_batch_mdc_last_repr_only(
        self,
        micro_batch: dict[str, Any],
        temperature: float,
    ) -> torch.Tensor | None:
        """Extract MDC last-token repr with minimal extra work.

        Used for building the detached mini-batch MDC-MCPO contrastive pool. Compared to
        `_forward_micro_batch(..., return_mdc_last_token_repr=True)`, this avoids computing
        (and padding back) token log-probs / entropy, and only materializes the last valid
        response token representation from the final hidden layer.
        """
        response_length = micro_batch["responses"].size(-1)
        multi_modal_inputs: dict[str, Any] = {}
        if "multi_modal_inputs" in micro_batch.keys():
            from verl.utils.model import extract_multi_modal_inputs

            multi_modal_inputs = extract_multi_modal_inputs(micro_batch["multi_modal_inputs"])

        with torch.autocast(device_type=self.device_name, dtype=self.param_dtype):
            input_ids = micro_batch["input_ids"]
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch["attention_mask"]
            position_ids = micro_batch["position_ids"]
            if position_ids.dim() == 3:  # qwen2vl mrope
                position_ids = position_ids.transpose(0, 1)

            # If we are not using remove-padding, we cannot easily avoid the log-prob path
            # without duplicating the non-rmpad logic; fallback to the full forward.
            if not self.use_remove_padding:
                _, _, last_repr = self._forward_micro_batch(
                    micro_batch=micro_batch,
                    temperature=temperature,
                    calculate_entropy=False,
                    return_mdc_last_token_repr=True,
                )
                return last_repr

            input_ids_rmpad, indices, cu_seqlens, *_ = unpad_input(input_ids.unsqueeze(-1), attention_mask)
            input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

            if position_ids.dim() == 3:
                position_ids_rmpad = (
                    index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices)
                    .transpose(0, 1)
                    .unsqueeze(1)
                )
            else:
                position_ids_rmpad = index_first_axis(
                    rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices
                ).transpose(0, 1)

            is_mask_all_zero = attention_mask.sum() == 0
            if is_mask_all_zero:
                input_ids_rmpad = torch.zeros(
                    (1, self.ulysses_sequence_parallel_size),
                    device=input_ids.device,
                    dtype=input_ids.dtype,
                )
                if position_ids.dim() == 3:
                    position_ids_rmpad = torch.zeros(
                        (position_ids.shape[0], 1, self.ulysses_sequence_parallel_size),
                        device=position_ids.device,
                        dtype=position_ids.dtype,
                    )
                else:
                    position_ids_rmpad = torch.zeros(
                        (1, self.ulysses_sequence_parallel_size),
                        device=position_ids.device,
                        dtype=position_ids.dtype,
                    )

            if "image_bound" in multi_modal_inputs:
                from verl.utils.dataset.vision_utils import process_multi_modal_inputs_for_minicpmo

                # `process_multi_modal_inputs_for_minicpmo` expects the original padded tensors.
                multi_modal_inputs = process_multi_modal_inputs_for_minicpmo(
                    input_ids, attention_mask, position_ids, cu_seqlens, multi_modal_inputs
                )

            pad_size = 0
            if self.use_ulysses_sp:
                is_vlm_model = hasattr(getattr(self.actor_module, "module", self.actor_module).config, "vision_config")
                if is_vlm_model:
                    input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad(
                        input_ids_rmpad,
                        position_ids_rmpad=position_ids_rmpad,
                        sp_size=self.ulysses_sequence_parallel_size,
                    )
                else:
                    input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                        input_ids_rmpad,
                        position_ids_rmpad=position_ids_rmpad,
                        sp_size=self.ulysses_sequence_parallel_size,
                    )

            extra_args: dict[str, Any] = {"output_hidden_states": True}
            if self.use_fused_kernels:
                extra_args["temperature"] = temperature
                extra_args["return_dict"] = True

            output = self.actor_module(
                input_ids=input_ids_rmpad,
                attention_mask=None,
                position_ids=position_ids_rmpad,
                **multi_modal_inputs,
                use_cache=False,
                **extra_args,
            )
            hidden_states = getattr(output, "hidden_states", None)
            if hidden_states is None or len(hidden_states) == 0:
                return None

            hidden_rmpad = hidden_states[-1].squeeze(0)  # (total_nnz, hidden)
            if self.use_ulysses_sp:
                hidden_rmpad = gather_outputs_and_unpad(
                    hidden_rmpad,
                    gather_dim=0,
                    unpad_dim=0,
                    padding_size=pad_size,
                )
            if is_mask_all_zero:
                hidden_rmpad = hidden_rmpad[:0]

            full_hidden = pad_input(
                hidden_states=hidden_rmpad,
                indices=indices,
                batch=batch_size,
                seqlen=seqlen,
            )  # (bsz, seqlen, hidden)
            resp_hidden = full_hidden[:, -response_length:, :]
            valid_cnt = micro_batch["response_mask"].sum(dim=-1).to(dtype=torch.long).clamp(min=1)
            last_idx = (valid_cnt - 1).view(-1, 1, 1)
            return resp_hidden.gather(dim=1, index=last_idx.expand(-1, 1, resp_hidden.size(-1))).squeeze(1)

    def _clip_grad_norm(self) -> torch.Tensor:
        assert self.config.grad_clip is not None
        if isinstance(self.actor_module, FSDP):
            grad_norm = self.actor_module.clip_grad_norm_(max_norm=self.config.grad_clip)
        elif isinstance(self.actor_module, FSDPModule):
            grad_norm = fsdp2_clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)

        if isinstance(grad_norm, DTensor):
            grad_norm = grad_norm.full_tensor()
        return grad_norm

    def _mcpo_prepare_inner_adaptation(self) -> tuple[torch.Tensor, list[tuple[nn.Parameter, torch.Tensor, float]]]:
        """Build first-order MAML-style fast weights from support grads without stepping the optimizer."""
        if self.actor_optimizer is None:
            raise RuntimeError("MCPO inner adaptation requires actor_optimizer")

        if self.scaler is not None:
            scale = float(self.scaler.get_scale())
            if scale > 0:
                inv_scale = 1.0 / scale
                with torch.no_grad():
                    for group in self.actor_optimizer.param_groups:
                        for param in group["params"]:
                            if param.grad is not None:
                                param.grad.mul_(inv_scale)

        grad_norm = self._clip_grad_norm()
        if not torch.isfinite(grad_norm).all():
            print(f"WARN: rank {torch.distributed.get_rank()} MCPO inner grad_norm is not finite: {grad_norm}")
            self.actor_optimizer.zero_grad(set_to_none=True)
            return grad_norm, []

        inner_updates: list[tuple[nn.Parameter, torch.Tensor, float]] = []
        with torch.no_grad():
            for group in self.actor_optimizer.param_groups:
                lr = self.mcpo_inner_lr if self.mcpo_inner_lr is not None else float(group.get("lr", 0.0))
                for param in group["params"]:
                    if param.grad is None:
                        continue
                    # Clone the actual applied update.
                    # FSDP/checkpointing may later mutate or replace `param.grad`, so storing
                    # a live grad reference can make the restore step use a mismatched tensor.
                    delta = param.grad.detach().clone()
                    inner_updates.append((param, delta, lr))
                    param.add_(delta, alpha=-lr)
        return grad_norm, inner_updates

    def _mcpo_prepare_inner_adaptation_from_loss(
        self,
        inner_loss: torch.Tensor,
    ) -> tuple[torch.Tensor, list[tuple[nn.Parameter, torch.Tensor, float]]]:
        """Build first-order fast weights directly from autograd grads of inner_loss."""
        if self.actor_optimizer is None:
            raise RuntimeError("MCPO inner adaptation requires actor_optimizer")

        param_with_lr: list[tuple[nn.Parameter, float]] = []
        for group in self.actor_optimizer.param_groups:
            lr = self.mcpo_inner_lr if self.mcpo_inner_lr is not None else float(group.get("lr", 0.0))
            for param in group["params"]:
                if param.requires_grad:
                    param_with_lr.append((param, lr))

        if not param_with_lr:
            return inner_loss.detach() * 0.0, []

        grads = torch.autograd.grad(
            inner_loss,
            [param for param, _ in param_with_lr],
            retain_graph=False,
            create_graph=False,
            allow_unused=True,
        )

        grad_sq_sum = inner_loss.detach().new_zeros(())
        inner_updates: list[tuple[nn.Parameter, torch.Tensor, float]] = []
        with torch.no_grad():
            for (param, lr), grad in zip(param_with_lr, grads):
                if grad is None:
                    continue
                delta = grad.detach()
                if not torch.isfinite(delta).all():
                    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else -1
                    print(f"WARN: rank {rank} MCPO inner grad has non-finite values")
                    for p_restore, d_restore, lr_restore in inner_updates:
                        p_restore.add_(d_restore, alpha=lr_restore)
                    return inner_loss.detach() * 0.0, []
                grad_sq_sum = grad_sq_sum + delta.float().pow(2).sum()
                delta = delta.clone()
                inner_updates.append((param, delta, lr))
                param.add_(delta, alpha=-lr)

        grad_norm = torch.sqrt(torch.clamp(grad_sq_sum, min=0.0))
        if not torch.isfinite(grad_norm).all():
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else -1
            print(f"WARN: rank {rank} MCPO inner grad_norm is not finite: {grad_norm}")
            self._mcpo_restore_inner_adaptation(inner_updates)
            return grad_norm, []
        return grad_norm, inner_updates

    @staticmethod
    def _mcpo_restore_inner_adaptation(inner_updates: Sequence[tuple[nn.Parameter, torch.Tensor, float]]) -> None:
        if not inner_updates:
            return
        with torch.no_grad():
            for param, grad, lr in inner_updates:
                param.add_(grad, alpha=lr)

    def prepare_mcpo_adapted_rollout(self, data: DataProto) -> dict[str, float]:
        """Temporarily adapt actor params on support data so rollout can sample query trajectories with theta'."""
        if not self.mcpo_enable:
            return {"actor/mcpo_rollout_inner_applied": 0.0}
        if self.actor_optimizer is None:
            raise RuntimeError("MCPO adapted rollout requires actor optimizer")
        if self._mcpo_active_inner_updates is not None:
            raise RuntimeError("MCPO adapted rollout is already active; clear it before preparing again")

        # Invalidate stale cache from previous step. A fresh cache is created only on successful adaptation.
        self._mcpo_cached_rollout_inner_updates = None
        self._mcpo_cached_rollout_inner_loss = 0.0
        self._mcpo_cached_rollout_inner_grad_norm = 0.0
        self._mcpo_cached_rollout_support_size = 0

        self.actor_module.train()
        temperature = data.meta_info["temperature"]

        select_keys = [
            "responses",
            "response_mask",
            "input_ids",
            "attention_mask",
            "position_ids",
            "old_log_probs",
            "advantages",
        ]
        if self.config.use_kl_loss:
            select_keys.append("ref_log_prob")
        if "rollout_is_weights" in data.batch.keys():
            select_keys.append("rollout_is_weights")
        if "rollout_log_probs" in data.batch.keys():
            select_keys.append("rollout_log_probs")

        non_tensor_select_keys = ["multi_modal_inputs"] if "multi_modal_inputs" in data.non_tensor_batch.keys() else []
        data = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)

        if self.config.use_dynamic_bsz:
            max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
            micro_batches, _ = prepare_dynamic_batch(data, max_token_len=max_token_len)
        else:
            micro_batches = data.split(self.config.ppo_micro_batch_size_per_gpu)

        loss_mode = self.config.policy_loss.get("loss_mode", "vanilla")
        pg_loss_agg_mode = "seq-mean-token-mean" if loss_mode in {"gspo", "sapo"} else self.config.loss_agg_mode

        self.actor_optimizer.zero_grad(set_to_none=True)
        num_micro_batches = len(micro_batches)
        inner_loss_value = 0.0

        for micro_batch in micro_batches:
            micro_batch = micro_batch.to(get_device_id())
            model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
            response_mask = model_inputs["response_mask"]

            _, log_prob = self._forward_micro_batch(model_inputs, temperature=temperature, calculate_entropy=False)
            if hasattr(self.config, "use_rollout_log_probs") and self.config.use_rollout_log_probs:
                old_log_prob = model_inputs["old_log_probs"]
            else:
                old_log_prob = log_prob.detach() if "old_log_probs" not in model_inputs else model_inputs["old_log_probs"]
            advantages = model_inputs["advantages"]
            rollout_is_weights = model_inputs.get("rollout_is_weights", None)
            pg_token_losses = self._compute_token_pg_losses(
                loss_mode=loss_mode,
                old_log_prob=old_log_prob,
                log_prob=log_prob,
                advantages=advantages,
                response_mask=response_mask,
                rollout_is_weights=rollout_is_weights,
            )
            if pg_token_losses is None:
                raise ValueError(f"Unsupported MCPO loss_mode={loss_mode}")

            support_loss = self._safe_agg_loss(
                loss_mat=pg_token_losses,
                loss_mask=response_mask,
                loss_agg_mode=pg_loss_agg_mode,
            )
            if self.config.use_kl_loss:
                ref_log_prob = model_inputs["ref_log_prob"]
                kld = kl_penalty(logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=self.config.kl_loss_type)
                support_kl = self._safe_agg_loss(
                    loss_mat=kld,
                    loss_mask=response_mask,
                    loss_agg_mode=self.config.loss_agg_mode,
                )
                support_loss = support_loss + support_kl * self.config.kl_loss_coef
            inner_loss_value += support_loss.detach().item()

            scaled_support_loss = support_loss / max(num_micro_batches, 1)
            if self.scaler is not None:
                self.scaler.scale(scaled_support_loss).backward()
            else:
                scaled_support_loss.backward()

        if num_micro_batches == 0:
            self.actor_optimizer.zero_grad(set_to_none=True)
            return {
                "actor/mcpo_rollout_inner_applied": 0.0,
                "actor/mcpo_rollout_inner_loss": 0.0,
            }

        inner_loss = torch.tensor(inner_loss_value / num_micro_batches, device=get_device_id(), dtype=torch.float32)

        inner_grad_norm, inner_updates = self._mcpo_prepare_inner_adaptation()
        self.actor_optimizer.zero_grad(set_to_none=True)

        if not inner_updates:
            return {
                "actor/mcpo_rollout_inner_applied": 0.0,
                "actor/mcpo_rollout_inner_loss": inner_loss.detach().item(),
                "actor/mcpo_rollout_inner_grad_norm": inner_grad_norm.detach().item(),
            }

        self._mcpo_active_inner_updates = list(inner_updates)
        # Cache rollout-stage inner adaptation for update_policy_mcpo to reuse once.
        self._mcpo_cached_rollout_inner_updates = list(inner_updates)
        self._mcpo_cached_rollout_inner_loss = float(inner_loss.detach().item())
        self._mcpo_cached_rollout_inner_grad_norm = float(inner_grad_norm.detach().item())
        self._mcpo_cached_rollout_support_size = int(len(data))
        return {
            "actor/mcpo_rollout_inner_applied": 1.0,
            "actor/mcpo_rollout_inner_loss": inner_loss.detach().item(),
            "actor/mcpo_rollout_inner_grad_norm": inner_grad_norm.detach().item(),
        }

    def clear_mcpo_adapted_rollout(self) -> dict[str, float]:
        """Restore original actor params after a temporary adapted rollout."""
        restored = 0.0
        if self._mcpo_active_inner_updates is not None:
            self._mcpo_restore_inner_adaptation(self._mcpo_active_inner_updates)
            self._mcpo_active_inner_updates = None
            restored = 1.0
        if self.actor_optimizer is not None:
            self.actor_optimizer.zero_grad(set_to_none=True)
        return {"actor/mcpo_rollout_restored": restored}

    def _optimizer_step(self):
        if self.scaler is not None:
            self.scaler.unscale_(self.actor_optimizer)
        grad_norm = self._clip_grad_norm()

        # if grad_norm is not finite, skip the update
        if self.scaler is not None:
            self.scaler.step(self.actor_optimizer)
            self.scaler.update()
        else:
            if not torch.isfinite(grad_norm):
                print(f"WARN: rank {torch.distributed.get_rank()} grad_norm is not finite: {grad_norm}")
                self.actor_optimizer.zero_grad()
            else:
                self.actor_optimizer.step()
        if getattr(self, "gradient_mcpo_enable", False) and self._gradient_mcpo_bank.max_age == 0:
            # A trainer step can contain multiple PPO optimizer steps.
            self._gradient_mcpo_bank.clear()
        return grad_norm

    def _apply_mgs_pcgrad_and_step(self, task_grad_buffers: dict[str, list[torch.Tensor]]):
        if self.mgs_pcgrad_util is None:
            raise RuntimeError("MGS PCGrad utility is not initialized")
        metrics: dict[str, float] = {}
        if len(task_grad_buffers) <= 1:
            for task_grads in task_grad_buffers.values():
                _set_grad_tensors(self.mgs_pcgrad_util.params, task_grads)
            grad_norm = self._optimizer_step()
            return grad_norm, metrics

        final_grad_tensors, mgs_metrics = self.mgs_pcgrad_util.apply_projection(task_grad_buffers)
        metrics.update(mgs_metrics)
        _set_grad_tensors(self.mgs_pcgrad_util.params, final_grad_tensors)
        grad_norm = self._optimizer_step()
        return grad_norm, metrics

    @torch.no_grad()
    def _prefill_gradient_mcpo_bank(
        self, mini_batch: DataProto, temperature: float, on_policy: bool, limit: int,
    ) -> dict[str, float]:
        """Cache a few domain-balanced sources before this optimizer step."""
        started = time.perf_counter()
        cap = min(limit, len(mini_batch))
        source_ids = mini_batch.batch.get("source_id")
        if source_ids is None:
            source_ids = self._encode_data_sources(mini_batch.non_tensor_batch["data_source"], device=torch.device("cpu"))
        if getattr(self, "gradient_mcpo_positive_only", False):
            eligible = (mini_batch.batch["advantages"].gt(0) & mini_batch.batch["response_mask"].bool()).any(dim=-1)
        else:
            eligible = (mini_batch.batch["advantages"].ne(0) & mini_batch.batch["response_mask"].bool()).any(dim=-1)
        prompts = [str(value) for value in mini_batch.non_tensor_batch["uid"]]
        indices = prefill_response_indices(prompts, source_ids.reshape(-1).tolist(), eligible.tolist(), cap)
        selected = mini_batch.select_idxs(indices)
        selected.batch["source_id"] = source_ids[indices]
        for micro_batch in selected.split(self.config.ppo_micro_batch_size_per_gpu):
            micro_batch = micro_batch.to(get_device_id())
            inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
            cached_entropy = inputs.get("mcpo_old_policy_entropy")
            entropy, log_prob, factors, mass = self._forward_micro_batch(
                inputs,
                temperature=temperature,
                calculate_entropy=cached_entropy is None,
                return_gradient_mcpo_factors=True,
            )
            use_rollout_log_probs = getattr(self.config, "use_rollout_log_probs", False)
            self._compute_gradient_mcpo_loss(
                inputs, factors, mass, entropy if cached_entropy is None else cached_entropy, log_prob,
                log_prob if on_policy and not use_rollout_log_probs else inputs["old_log_probs"],
                rollout_weights=inputs.get("rollout_is_weights"), prefill_only=True,
            )
        if inputs["responses"].is_cuda:
            torch.cuda.synchronize(inputs["responses"].device)
        return {
            "actor/mcpo_prefill_seconds": time.perf_counter() - started,
            "actor/mcpo_prefill_cached_responses": float(self._gradient_mcpo_bank.size),
        }

    def _compute_gradient_mcpo_loss(
        self,
        model_inputs: dict[str, Any],
        token_sketches: torch.Tensor | SparseReadoutTokens,
        retained_probability_mass: torch.Tensor,
        entropy: torch.Tensor,
        current_log_probs: torch.Tensor,
        old_log_probs: torch.Tensor,
        rollout_weights: torch.Tensor | None = None,
        *,
        polarity_probe: list[torch.Tensor] | None = None,
        prefill_only: bool = False,
    ) -> tuple[torch.Tensor | None, dict[str, float], torch.Tensor | None]:
        """Compute signed segment relations and update the detached GPU bank.

        contrastive mode returns a differentiable InfoNCE loss (and no gate).
        gate mode returns no loss; instead every relation score is a constant and
        the per-segment modulation 1 + beta * (supportive - competing) is returned
        as a per-token weight matrix for the PG loss.
        """

        gate_mode = self.gradient_mcpo_usage == "gate"
        split_readout = getattr(self, "gradient_mcpo_pair_mining", "signed_top") == "split_readout"
        logit_scaling = getattr(self, "gradient_mcpo_logit_scaling", "none")
        scale_logits = logit_scaling == "anchor_mean_abs" and not gate_mode
        uniform_shuffle = getattr(self, "gradient_mcpo_shuffle_mode", "legacy") == "uniform_selected"
        semantic_tokens = token_sketches if isinstance(token_sketches, SemanticGradientTokens) else None
        readout_tokens = token_sketches if isinstance(token_sketches, SparseReadoutTokens) else None
        track_selected_labels = split_readout or uniform_shuffle or (semantic_tokens is not None)
        selected_logit_magnitudes = []
        applied_logit_scales = []
        if semantic_tokens is not None:
            token_sketches = semantic_tokens.hidden
        elif readout_tokens is not None:
            token_sketches = readout_tokens.hidden
        if gate_mode:
            token_sketches = token_sketches.detach()
            current_log_probs = current_log_probs.detach()
            if semantic_tokens is not None:
                semantic_tokens = semantic_tokens._replace(hidden=token_sketches)
            if readout_tokens is not None:
                readout_tokens = readout_tokens._replace(hidden=token_sketches)
        zero_source = token_sketches if isinstance(token_sketches, torch.Tensor) else current_log_probs
        zero = zero_source.sum(dtype=torch.float32) * 0.0
        use_fixed_scale = split_readout or (logit_scaling == "fixed" and not gate_mode)
        fixed_scale = zero.new_tensor(self.gradient_mcpo_fixed_logit_scale) if use_fixed_scale else None
        reference_threshold = (
            self.gradient_mcpo_fixed_logit_scale * self.gradient_mcpo_min_reference_strength if split_readout else 0.0
        )
        metrics = {
            "actor/mcpo_loss": 0.0,
            "actor/mcpo_weighted_loss": 0.0,
            "actor/mcpo_cross_loss": 0.0,
            "actor/mcpo_in_loss": 0.0,
            "actor/mcpo_cross_loss_sum": 0.0,
            "actor/mcpo_in_loss_sum": 0.0,
            "actor/mcpo_positive_interaction": 0.0,
            "actor/mcpo_negative_interaction": 0.0,
            "actor/mcpo_interaction_margin": 0.0,
            "actor/mcpo_raw_positive_interaction": 0.0,
            "actor/mcpo_raw_negative_interaction": 0.0,
            "actor/mcpo_raw_interaction_margin": 0.0,
            "actor/mcpo_raw_interaction_std": 0.0,
            "actor/mcpo_score_abs_mean": 0.0,
            "actor/mcpo_raw_score_abs_mean": 0.0,
            "actor/mcpo_score_over_temperature_abs_mean": 0.0,
            "actor/mcpo_selected_relation_ratio": 0.0,
            "actor/mcpo_supportive_mass": 0.0,
            "actor/mcpo_competing_mass": 0.0,
            "actor/mcpo_cancellation_ratio": 0.0,
            "actor/mcpo_cross_supportive_mass": 0.0,
            "actor/mcpo_cross_competing_mass": 0.0,
            "actor/mcpo_cross_cancellation_ratio": 0.0,
            "actor/mcpo_in_supportive_mass": 0.0,
            "actor/mcpo_in_competing_mass": 0.0,
            "actor/mcpo_in_cancellation_ratio": 0.0,
            "actor/mcpo_interaction_std": 0.0,
            "actor/mcpo_positive_interaction_p10": 0.0,
            "actor/mcpo_positive_interaction_p50": 0.0,
            "actor/mcpo_positive_interaction_p90": 0.0,
            "actor/mcpo_negative_interaction_p10": 0.0,
            "actor/mcpo_negative_interaction_p50": 0.0,
            "actor/mcpo_negative_interaction_p90": 0.0,
            "actor/mcpo_cross_anchor_coverage": 0.0,
            "actor/mcpo_in_anchor_coverage": 0.0,
            "actor/mcpo_cross_positive_anchor_coverage": 0.0,
            "actor/mcpo_cross_negative_anchor_coverage": 0.0,
            "actor/mcpo_in_positive_anchor_coverage": 0.0,
            "actor/mcpo_in_negative_anchor_coverage": 0.0,
            "actor/mcpo_in_cross_prompt_positive_anchor_coverage": 0.0,
            "actor/mcpo_in_cross_prompt_negative_anchor_coverage": 0.0,
            "actor/mcpo_positive_relation_ratio": 0.0,
            "actor/mcpo_cross_positive_relation_ratio": 0.0,
            "actor/mcpo_in_positive_relation_ratio": 0.0,
            "actor/mcpo_different_prompt_relation_ratio": 0.0,
            "actor/mcpo_case_records_logged": 0.0,
            "actor/mcpo_cross_positive_relations": 0.0,
            "actor/mcpo_cross_negative_relations": 0.0,
            "actor/mcpo_cross_unselected_relations": 0.0,
            "actor/mcpo_in_positive_relations": 0.0,
            "actor/mcpo_in_negative_relations": 0.0,
            "actor/mcpo_in_unselected_relations": 0.0,
            "actor/mcpo_cross_active_anchors": 0.0,
            "actor/mcpo_in_active_anchors": 0.0,
            "actor/mcpo_cross_only_positive_anchors": 0.0,
            "actor/mcpo_cross_only_negative_anchors": 0.0,
            "actor/mcpo_in_only_positive_anchors": 0.0,
            "actor/mcpo_in_only_negative_anchors": 0.0,
            "actor/mcpo_inactive_anchors": 0.0,
            "actor/mcpo_same_prompt_relations": 0.0,
            "actor/mcpo_different_prompt_relations": 0.0,
            "actor/mcpo_candidate_responses": 0.0,
            "actor/mcpo_current_candidate_responses": 0.0,
            "actor/mcpo_bank_candidate_responses": 0.0,
            "actor/mcpo_candidate_segments": 0.0,
            "actor/mcpo_pair_scores": 0.0,
            "actor/mcpo_segments_per_response": 0.0,
            "actor/mcpo_segment_length_mean": 0.0,
            "actor/mcpo_segment_length_std": 0.0,
            "actor/mcpo_segment_length_max": 0.0,
            "actor/mcpo_relation_length_mean": 0.0,
            "actor/mcpo_unique_candidate_responses": 0.0,
            "actor/mcpo_candidate_max_reuse_ratio": 0.0,
            "actor/mcpo_positive_source_responses": 0.0,
            "actor/mcpo_negative_source_responses": 0.0,
            "actor/mcpo_candidate_cutpoints": 0.0,
            "actor/mcpo_selected_cutpoints": 0.0,
            "actor/mcpo_cutpoint_retention_rate": 0.0,
            "actor/mcpo_cutpoint_threshold": 0.0,
            "actor/mcpo_boundary_score_mean": 0.0,
            "actor/mcpo_active_token_ratio": 0.0,
            "actor/mcpo_sketch_compute_ms": 0.0,
            "actor/mcpo_total_compute_ms": 0.0,
            "actor/mcpo_sketch_graph_memory_mb": 0.0,
            "actor/mcpo_segment_sketch_norm": 0.0,
            "actor/mcpo_bank_responses": float(self._gradient_mcpo_bank.size),
            "actor/mcpo_bank_segments": float(self._gradient_mcpo_bank.segment_count),
            "actor/mcpo_bank_domains": float(self._gradient_mcpo_bank.domain_count),
            "actor/mcpo_source_age_zero_ratio": 0.0,
            "actor/mcpo_source_age_le2_ratio": 0.0,
            "actor/mcpo_source_age_gt2_ratio": 0.0,
            "actor/mcpo_bank_age_mean": 0.0,
            "actor/mcpo_bank_age_max": 0.0,
            "actor/mcpo_bank_memory_mb": 0.0,
            "actor/mcpo_sparse_probability_mass": 0.0,
            "actor/mcpo_temperature": float(self.gradient_mcpo_temperature),
            "actor/mcpo_relation_keep_ratio": float(self.gradient_mcpo_relation_keep_ratio),
            "actor/mcpo_score_cosine": float(self.gradient_mcpo_score_mode == "cosine"),
            "actor/mcpo_coef": float(self.gradient_mcpo_coef),
            "actor/mcpo_polarity_shuffled": float(self.gradient_mcpo_polarity_mode == "shuffled"),
            "actor/mcpo_loss_compute_ms": 0.0,
        }
        if readout_tokens is None:
            metrics["actor/mcpo_pair_score_estimated_flops"] = 0.0
        for domain in range(5):
            prefix = f"actor/mcpo_domain_{domain}"
            metrics[f"{prefix}_segments_per_response"] = 0.0
            metrics[f"{prefix}_active_segment_ratio"] = 0.0
            metrics[f"{prefix}_cutpoint_retention_rate"] = 0.0
            metrics[f"{prefix}_active_token_ratio"] = 0.0
            metrics[f"{prefix}_sparse_probability_mass"] = 0.0
            for source_domain in range(5):
                pair_prefix = f"actor/mcpo_domain_pair_{domain}_{source_domain}"
                metrics[f"{pair_prefix}_positive_relations"] = 0.0
                metrics[f"{pair_prefix}_negative_relations"] = 0.0
                metrics[f"{pair_prefix}_supportive_mass"] = 0.0
                metrics[f"{pair_prefix}_competing_mass"] = 0.0
                metrics[f"{pair_prefix}_cancellation"] = 0.0
        required = (token_sketches, retained_probability_mass, entropy, current_log_probs, old_log_probs)
        if any(value is None for value in required) or "source_id" not in model_inputs:
            return zero, metrics, None

        profile_start = None
        if self.gradient_mcpo_profile and token_sketches.is_cuda:
            torch.cuda.synchronize(token_sketches.device)
            profile_start = time.perf_counter()

        response_mask = model_inputs["response_mask"].to(device=token_sketches.device).bool()
        advantages = model_inputs["advantages"].to(device=token_sketches.device, dtype=torch.float32)
        source_ids = model_inputs["source_id"].to(device=token_sketches.device, dtype=torch.long).reshape(-1)
        responses_for_cases = model_inputs.get("responses")
        case_logging_enabled = not prefill_only and bool(getattr(self, "gradient_mcpo_case_logging", False)) and (
            not torch.distributed.is_initialized()
            or torch.distributed.get_rank() == 0
        )
        token_case_enabled = readout_tokens is None and case_logging_enabled and bool(
            getattr(self, "gradient_mcpo_token_case_logging", False)
        )
        if token_case_enabled and self._gradient_mcpo_token_case_record_step != self._gradient_mcpo_update_step:
            self._gradient_mcpo_token_case_record_step = self._gradient_mcpo_update_step
            self._gradient_mcpo_token_case_record_count = 0
        probe_interval = getattr(self, "gradient_mcpo_case_log_interval", 25)
        capture_token_factors = token_case_enabled and (
            self._gradient_mcpo_update_step % probe_interval in {0, probe_interval - 1}
        )
        input_ids_for_cases = model_inputs.get("input_ids")
        attention_for_cases = model_inputs.get("attention_mask")
        prompt_width = (
            int(input_ids_for_cases.size(-1) - responses_for_cases.size(-1))
            if isinstance(input_ids_for_cases, torch.Tensor)
            and isinstance(responses_for_cases, torch.Tensor)
            else 0
        )
        boundary_entropy = entropy
        if getattr(self, "gradient_mcpo_entropy_source", "actor") == "old_policy":
            boundary_entropy = model_inputs.get("mcpo_old_policy_entropy")
            if boundary_entropy is None:
                raise ValueError("old-policy MCPO segmentation requires cached old-policy entropy")
        boundary_scores = (
            -current_log_probs.detach() if self.gradient_mcpo_segment_mode == "nll" else boundary_entropy.detach()
        )
        # Filter out empty <think>\n</think> non-thinking shortcuts and template header/wrapper tokens
        # so MCPO strictly partitions and contrasts genuine interior reasoning segments.
        mcpo_response_mask = response_mask
        empty_think_filtered_ratio = 0.0
        reasoning_token_ratio = 1.0
        if isinstance(responses_for_cases, torch.Tensor) and responses_for_cases.shape == response_mask.shape:
            think_start_id = int(getattr(self, "gradient_mcpo_think_start_token_id", 151667))
            think_end_id = int(getattr(self, "gradient_mcpo_think_end_token_id", 151668))
            has_think_start = (responses_for_cases.eq(think_start_id) & response_mask.bool()).any(dim=-1)
            if bool(has_think_start.any()):
                bsz, seq_len = response_mask.shape
                dev = response_mask.device
                pos = torch.arange(seq_len, device=dev).unsqueeze(0).expand(bsz, seq_len)
                valid_bool = response_mask.bool()
                # First <think> position in prefix (within first 16 tokens)
                start_hits = valid_bool & responses_for_cases.eq(think_start_id) & pos.lt(16)
                has_prefix_start = start_hits.any(dim=-1)
                first_start = torch.where(start_hits, pos, torch.full_like(pos, seq_len)).min(dim=-1).values
                # First </think> position strictly after first_start
                end_hits = valid_bool & responses_for_cases.eq(think_end_id) & pos.gt(first_start.unsqueeze(-1))
                has_end = end_hits.any(dim=-1)
                first_end = torch.where(end_hits, pos, torch.full_like(pos, seq_len)).min(dim=-1).values
                # Skip <think> tag and immediate leading newline token(s) (198='\n', 271='\n\n')
                body_start = (first_start + 1).clamp(max=seq_len)
                next_idx = body_start.clamp(max=max(seq_len - 1, 0))
                next_tok = responses_for_cases.gather(1, next_idx.unsqueeze(-1)).squeeze(-1)
                is_nl = next_tok.eq(198) | next_tok.eq(271)
                body_start = torch.where(body_start.lt(first_end) & is_nl, body_start + 1, body_start)
                # Interior reasoning body strictly inside [body_start, first_end)
                interior = valid_bool & pos.ge(body_start.unsqueeze(-1)) & pos.lt(first_end.unsqueeze(-1))
                interior_counts = interior.sum(dim=-1)
                min_body = max(int(self.gradient_mcpo_min_segment_tokens), 8)
                is_empty_think = has_prefix_start & has_end & interior_counts.lt(min_body)
                # For responses with prefix <think>, keep only interior reasoning tokens (0 if empty <think></think>)
                keep_mask = torch.where(
                    has_prefix_start.unsqueeze(-1),
                    interior & (~is_empty_think.unsqueeze(-1)),
                    valid_bool,
                )
                mcpo_response_mask = response_mask * keep_mask.to(dtype=response_mask.dtype)
                empty_think_filtered_ratio = float(is_empty_think.float().mean().item())
                denom = float(valid_bool.sum().item())
                reasoning_token_ratio = float(keep_mask.sum().item() / max(denom, 1.0))

        partition = build_reasoning_segments(
            boundary_scores,
            mcpo_response_mask,
            max_segments=self.gradient_mcpo_max_segments,
            threshold_mode=self.gradient_mcpo_threshold_mode,
            threshold=self.gradient_mcpo_entropy_threshold,
            minimum_span=self.gradient_mcpo_min_segment_tokens,
            partition_mode=self.gradient_mcpo_segment_mode,
            random_seed=self.gradient_mcpo_sketch_seed + self._gradient_mcpo_update_step,
        )

        coefficients, active_tokens = grpo_active_coefficients(
            current_log_probs=(
                current_log_probs.detach()
                if (readout_tokens is not None or semantic_tokens is not None)
                else current_log_probs
            ),
            old_log_probs=old_log_probs,
            advantages=advantages,
            response_mask=mcpo_response_mask,
            clip_low=float(self.config.clip_ratio_low or self.config.clip_ratio),
            clip_high=float(self.config.clip_ratio_high or self.config.clip_ratio),
            dual_clip=float(self.config.clip_ratio_c),
            group_size=self.gradient_mcpo_group_size,
            rollout_weights=rollout_weights,
        )
        readout_rows = None
        reference_rows = None
        segment_sketches = None
        segment_reprs = None
        if semantic_tokens is not None:
            segment_sketches, segment_reprs, coefficient_valid, _ = aggregate_semantic_segments(
                semantic_tokens,
                coefficients,
                partition.segment_ids,
                max_segments=self.gradient_mcpo_max_segments,
                positive_only=getattr(self, "gradient_mcpo_positive_only", True),
                advantages=advantages,
            )
            segment_norms = segment_sketches.detach().norm(dim=-1)
            segment_valid = partition.segment_valid & coefficient_valid
            if bool(segment_valid.any()):
                with torch.no_grad():
                    batch_repr_mean = segment_reprs[segment_valid].detach().float().mean(dim=0)
                    prev_center = getattr(self, "_gradient_mcpo_repr_mean", None)
                    if prev_center is None or prev_center.shape != batch_repr_mean.shape:
                        self._gradient_mcpo_repr_mean = batch_repr_mean.clone()
                    else:
                        prev_center = prev_center.to(device=batch_repr_mean.device, dtype=torch.float32)
                        self._gradient_mcpo_repr_mean = 0.99 * prev_center + 0.01 * batch_repr_mean
        elif readout_tokens is None:
            segment_sketches, coefficient_valid, _ = aggregate_segment_sketches(
                token_sketches,
                coefficients,
                partition.segment_ids,
                max_segments=self.gradient_mcpo_max_segments,
            )
            segment_norms = segment_sketches.detach().norm(dim=-1)
            segment_valid = partition.segment_valid & coefficient_valid
        elif split_readout:
            # Use disjoint anchor tokens for labels and training. Alternate the
            # split across policy updates and store only the detached source half.
            positions = torch.arange(response_mask.size(-1), device=response_mask.device)
            reference_tokens = positions.remainder(2).eq(self._gradient_mcpo_update_step % 2)
            with torch.no_grad():
                reference_rows, reference_norms = aggregate_sparse_readout(
                    readout_tokens, 2 * coefficients * reference_tokens, partition.segment_ids,
                    self.gradient_mcpo_max_segments,
                )
            readout_rows, segment_norms = aggregate_sparse_readout(
                readout_tokens, 2 * coefficients * ~reference_tokens, partition.segment_ids,
                self.gradient_mcpo_max_segments,
            )
            segment_valid = partition.segment_valid & segment_norms.gt(0) & reference_norms.gt(0)
        else:
            readout_rows, segment_norms = aggregate_sparse_readout(
                readout_tokens, coefficients, partition.segment_ids, self.gradient_mcpo_max_segments,
            )
            segment_valid = partition.segment_valid & segment_norms.gt(0)
        gate_weights = (
            torch.ones(
                (token_sketches.size(0), self.gradient_mcpo_max_segments),
                device=token_sketches.device,
                dtype=torch.float32,
            )
            if gate_mode
            else None
        )
        gate_asymmetries: list[float] = []

        strict_prompt_uid = (readout_rows is not None) or (semantic_tokens is not None)
        raw_uid = model_inputs.get("uid", None)
        if raw_uid is None:
            if strict_prompt_uid:
                raise ValueError("exact_readout/semantic_gradient requires prompt UIDs for cross-prompt selection")
            batch_size = token_sketches.size(0)
            first_uid = self._gradient_mcpo_update_step * max(batch_size, 1)
            prompt_uids = list(range(first_uid, first_uid + batch_size))
        elif strict_prompt_uid:
            # Factorization by microbatch changes identity across bank insertions.
            uid_values = raw_uid.detach().cpu().numpy() if isinstance(raw_uid, torch.Tensor) else np.asarray(raw_uid)
            prompt_uids = [str(uid) for uid in uid_values.reshape(-1)]
            if len(prompt_uids) != token_sketches.size(0):
                raise ValueError("exact_readout/semantic_gradient requires one prompt UID per response")
        else:
            prompt_uids = as_torch_index(raw_uid, device=token_sketches.device).reshape(-1).tolist()

        current_records: list[GradientMCPORecord] = []
        bank_dtype = torch.float16
        row_records: dict[int, GradientMCPORecord] = {}
        rollout_uids = model_inputs.get("mcpo_rollout_uid")
        if rollout_uids is not None:
            rollout_uids = rollout_uids.tolist()
        for row in range(token_sketches.size(0)):
            if not bool(segment_valid[row].any()):
                continue
            if rollout_uids is not None:
                record_uid = rollout_uids[row]
            else:
                record_uid = int(getattr(self, "_gradient_mcpo_record_counter", 0))
                self._gradient_mcpo_record_counter = record_uid + 1
            valid_mass = retained_probability_mass[row][response_mask[row]]
            prompt_token_ids = None
            response_token_ids = None
            if case_logging_enabled:
                if isinstance(responses_for_cases, torch.Tensor):
                    response_token_ids = responses_for_cases[row][response_mask[row]].detach().to(
                        device="cpu", dtype=torch.int32
                    )
                if isinstance(input_ids_for_cases, torch.Tensor) and prompt_width > 0:
                    prompt_slice = input_ids_for_cases[row, :prompt_width]
                    if isinstance(attention_for_cases, torch.Tensor):
                        prompt_slice = prompt_slice[attention_for_cases[row, :prompt_width].bool()]
                    prompt_token_ids = prompt_slice.detach().to(device="cpu", dtype=torch.int32)
            valid_advantages = advantages[row][response_mask[row]]
            probe_token_factors = None
            if (
                capture_token_factors
                and self._gradient_mcpo_token_case_record_count
                < self.gradient_mcpo_token_case_max_records_per_step
            ):
                eligible: list[tuple[int, int, int]] = []
                for index in torch.nonzero(segment_valid[row], as_tuple=False).flatten().tolist():
                    start = int(partition.boundaries[row, index].item())
                    end = int(partition.boundaries[row, index + 1].item())
                    if 0 < end - start <= self.gradient_mcpo_token_case_max_segment_tokens:
                        eligible.append((end - start, int(index), start))
                remaining = self.gradient_mcpo_token_case_max_tokens_per_record
                probe_token_factors = {}
                for length, index, start in sorted(eligible):
                    if length > remaining:
                        continue
                    weighted = (
                        token_sketches[row, start : start + length].detach()
                        * coefficients[row, start : start + length, None].detach()
                    )
                    probe_token_factors[index] = weighted.to(device="cpu", dtype=torch.float16)
                    remaining -= length
                if probe_token_factors:
                    self._gradient_mcpo_token_case_record_count += 1
            source_rows = reference_rows[row] if split_readout else (readout_rows[row] if readout_rows is not None else None)
            record = GradientMCPORecord(
                uid=record_uid,
                prompt_uid=prompt_uids[row],
                source_id=int(source_ids[row].item()),
                step=int(self._gradient_mcpo_update_step),
                segment_sketches=(
                    segment_sketches[row].detach().to(dtype=bank_dtype) if segment_sketches is not None else None
                ),
                segment_valid=segment_valid[row].detach(),
                segment_lengths=partition.segment_lengths[row].detach(),
                boundaries=partition.boundaries[row].detach(),
                retained_probability_mass=float(valid_mass.mean().item()) if valid_mass.numel() else 0.0,
                prompt_token_ids=prompt_token_ids,
                response_token_ids=response_token_ids,
                response_advantage=float(valid_advantages.mean().item()) if valid_advantages.numel() else 0.0,
                probe_token_factors=probe_token_factors,
                readout_rows=(
                    [SparseReadoutRows(r.ids, r.values.detach()) for r in source_rows]
                    if source_rows is not None else None
                ),
                readout_norms=(reference_norms if split_readout else segment_norms)[row].clone()
                if source_rows is not None else None,
                segment_reprs=(
                    segment_reprs[row].detach().to(dtype=bank_dtype) if segment_reprs is not None else None
                ),
            )
            current_records.append(record)
            row_records[row] = record

        if prefill_only:
            for record in current_records:
                self._gradient_mcpo_bank.add(record)
            return zero, metrics, None

        scope_losses: dict[str, list[torch.Tensor]] = {"cross": [], "in": []}
        scope_polarity_terms = {"cross": [], "in": []} if polarity_probe is not None else None
        positive_values: list[torch.Tensor] = []
        negative_values: list[torch.Tensor] = []
        repr_positive_values: list[torch.Tensor] = []
        repr_negative_values: list[torch.Tensor] = []
        raw_positive_values: list[torch.Tensor] = []
        raw_negative_values: list[torch.Tensor] = []
        score_values: list[torch.Tensor] = []
        raw_score_values: list[torch.Tensor] = []
        cancellation_values: list[torch.Tensor] = []
        reference_agreements: list[torch.Tensor] = []
        label_agreements: list[torch.Tensor] = []
        negative_softmax_masses: list[torch.Tensor] = []
        active_pair_counts = {"positive": [], "negative": []}
        scope_positive_values: dict[str, list[torch.Tensor]] = {"cross": [], "in": []}
        scope_negative_values: dict[str, list[torch.Tensor]] = {"cross": [], "in": []}
        scope_cancellation_values: dict[str, list[torch.Tensor]] = {"cross": [], "in": []}
        current_record_uids = {record.uid for record in current_records}
        candidate_use_counts: dict[int, int] = {}
        positive_source_uids: set[int] = set()
        negative_source_uids: set[int] = set()
        relation_lengths: list[float] = []
        in_cross_prompt_positive_anchors: set[tuple[int, int]] = set()
        in_cross_prompt_negative_anchors: set[tuple[int, int]] = set()
        bank_ages: list[int] = []
        relation_counts = {
            "cross_positive": 0,
            "cross_negative": 0,
            "cross_unselected": 0,
            "in_positive": 0,
            "in_negative": 0,
            "in_unselected": 0,
            "cross_active": 0,
            "in_active": 0,
            "cross_only_positive": 0,
            "cross_only_negative": 0,
            "in_only_positive": 0,
            "in_only_negative": 0,
            "inactive": 0,
            "same_prompt": 0,
            "different_prompt": 0,
            "cross_inactive": 0,
            "in_inactive": 0,
        }
        candidate_responses = 0
        current_candidate_responses = 0
        bank_candidate_responses = 0
        candidate_segments = 0
        pair_scores = 0
        zero_pair_counts = {"cross": 0, "in": 0}
        scope_pair_counts = {"cross": 0, "in": 0}
        domain_pair_values: dict[tuple[int, int], dict[str, list[torch.Tensor]]] = {}
        case_probe_due = (
            DataParallelPPOActor._gradient_mcpo_case_probe_due(self)
            if case_logging_enabled else False
        )
        case_candidates: list[dict[str, Any]] = []
        token_case_candidates: dict[tuple[int, int, str], dict[str, Any]] = {}

        for row in range(token_sketches.size(0)):
            valid_target_indices = torch.nonzero(segment_valid[row], as_tuple=False).squeeze(-1)
            target_record = row_records.get(row)
            if valid_target_indices.numel() == 0 or target_record is None:
                continue
            target_prompt_uid = target_record.prompt_uid
            target_source_id = int(source_ids[row].item())
            for scope_name, cross_domain in (("cross", True), ("in", False)):
                candidates = self._gradient_mcpo_bank.candidates(
                    source_id=target_source_id,
                    uid=target_record.uid,
                    step=self._gradient_mcpo_update_step,
                    cross_domain=cross_domain,
                    extra_records=current_records,
                    exclude_prompt_uid=target_prompt_uid if strict_prompt_uid else None,
                )
                candidate_responses += len(candidates)
                current_count = sum(record.uid in current_record_uids for record in candidates)
                current_candidate_responses += current_count
                bank_candidate_responses += len(candidates) - current_count
                candidate_segments += sum(int(record.segment_valid.sum().item()) for record in candidates)
                for candidate in candidates:
                    candidate_use_counts[candidate.uid] = candidate_use_counts.get(candidate.uid, 0) + 1
                positive_by_target = {int(index): [] for index in valid_target_indices.tolist()}
                negative_by_target = {int(index): [] for index in valid_target_indices.tolist()}
                scales_by_target = {}
                mass_by_target = {
                    int(index): ([], []) for index in valid_target_indices.tolist()
                }
                candidate_chunks_by_target = {
                    int(index): [] for index in valid_target_indices.tolist()
                }

                # Build the complete candidate set for each target segment first.
                # Sign filtering and top-fraction selection must operate over this
                # full anchor/scope pool, rather than independently per response.
                for source_record in candidates:
                    source_valid = source_record.segment_valid.to(device=token_sketches.device, dtype=torch.bool)
                    if not bool(source_valid.any()):
                        continue
                    reference_scores = None
                    repr_scores = None
                    if semantic_tokens is not None:
                        kappa_scores, repr_scores = semantic_transfer_and_similarity(
                            segment_sketches[row],
                            segment_reprs[row],
                            source_record,
                            repr_center=getattr(self, "_gradient_mcpo_repr_mean", None),
                        )
                        raw_scores = kappa_scores
                        cosine_scores = kappa_scores
                    elif readout_rows is None:
                        raw_scores, cosine_scores = segment_interaction_scores(
                            segment_sketches[row], source_record
                        )
                    else:
                        with torch.no_grad():
                            raw_scores = torch.stack([
                                torch.stack([sparse_readout_dot(t, s) for s in source_record.readout_rows])
                                for t in readout_rows[row]
                            ])
                            if split_readout:
                                reference_scores = torch.stack([
                                    torch.stack([sparse_readout_dot(t, s) for s in source_record.readout_rows])
                                    for t in reference_rows[row]
                                ])
                            elif self.gradient_mcpo_score_mode == "cosine":
                                norm_products = segment_norms[row, :, None] * source_record.readout_norms[None, :]
                                cosine_scores = (raw_scores / norm_products.clamp_min(1e-12)).clamp(-1.0, 1.0)
                    scores = (
                        kappa_scores
                        if semantic_tokens is not None
                        else (cosine_scores if self.gradient_mcpo_score_mode == "cosine" else raw_scores)
                    )
                    valid_pair = segment_valid[row][:, None] & source_valid[None, :]
                    valid_count = int(valid_pair.sum().item())
                    pair_scores += valid_count
                    scope_pair_counts[scope_name] += valid_count
                    if readout_rows is not None:
                        zero_pair_counts[scope_name] += int((valid_pair & raw_scores.eq(0)).sum().item())
                    bank_ages.append(max(0, self._gradient_mcpo_update_step - int(source_record.step)))
                    pair_key = (target_source_id, int(source_record.source_id))
                    pair_bucket = domain_pair_values.setdefault(pair_key, {"positive": [], "negative": []})
                    for target_index in valid_target_indices.tolist():
                        source_indices = torch.nonzero(
                            valid_pair[target_index], as_tuple=False
                        ).squeeze(-1)
                        values = scores[target_index].index_select(0, source_indices)
                        raw_values = raw_scores[target_index].index_select(0, source_indices)
                        if values.numel() == 0:
                            continue
                        score_values.extend(values.detach().unbind())
                        raw_score_values.extend(raw_values.detach().unbind())
                        reference_values = (
                            reference_scores[target_index].index_select(0, source_indices)
                            if reference_scores is not None else None
                        )
                        repr_values = (
                            repr_scores[target_index].index_select(0, source_indices)
                            if repr_scores is not None else None
                        )
                        candidate_chunks_by_target[target_index].append(
                            (values, raw_values, source_record, source_indices, pair_bucket, reference_values, repr_values)
                        )

                # First split by sign, then retain the strongest top-q fraction
                # independently within the positive and negative pools.
                for target_index in valid_target_indices.tolist():
                    chunks = candidate_chunks_by_target[target_index]
                    if not chunks:
                        continue
                    membership = torch.cat([chunk[0].detach() for chunk in chunks], dim=0)
                    shuffle_offset = self._gradient_mcpo_update_step + row + target_index + int(scope_name == "in")
                    if split_readout:
                        references = torch.cat([chunk[5] for chunk in chunks])
                        source_prompts = [
                            chunk[2].prompt_uid for chunk in chunks for _ in range(chunk[0].numel())
                        ]
                        positive_all, negative_all = split_readout_masks(
                            references, membership, source_prompts, reference_threshold,
                            self.gradient_mcpo_pairs_per_polarity,
                        )
                    else:
                        if self.gradient_mcpo_polarity_mode == "shuffled" and not uniform_shuffle and membership.numel() > 1:
                            membership = membership.roll(1 + shuffle_offset % (membership.numel() - 1))
                        rank_scores = None
                        if semantic_tokens is not None and chunks[0][6] is not None:
                            repr_membership = torch.cat([chunk[6].detach() for chunk in chunks], dim=0)
                            rank_scores = joint_gradient_hypersphere_rank(membership, repr_membership)
                        positive_all, negative_all = signed_top_fraction_masks(
                            membership,
                            self.gradient_mcpo_relation_keep_ratio,
                            rank_scores=rank_scores,
                        )
                    if track_selected_labels and positive_all.any() and negative_all.any():
                        selected = positive_all | negative_all
                        training_sign = membership[selected].gt(0)
                        if split_readout:
                            reference_agreements.append(training_sign.eq(positive_all[selected]).float())
                        if self.gradient_mcpo_polarity_mode == "shuffled":
                            generator = None
                            if uniform_shuffle:
                                seed = self.gradient_mcpo_sketch_seed + 104729 * target_record.uid
                                seed += 2 * target_index + int(scope_name == "in")
                                generator = torch.Generator(device="cpu").manual_seed(seed)
                            positive_all, negative_all = shuffle_selected_polarities(
                                positive_all, negative_all, shuffle_offset, generator=generator,
                            )
                        label_agreements.append(training_sign.eq(positive_all[selected]).float())
                    if fixed_scale is not None:
                        scales_by_target[target_index] = fixed_scale
                    if scale_logits:
                        # Shuffling moves memberships while preserving the magnitudes
                        # used to calibrate this anchor's selected logits.
                        selected = membership[positive_all | negative_all]
                        if selected.numel():
                            scales_by_target[target_index] = selected.abs().mean().clamp_min(1e-12)

                    offset = 0
                    for values, raw_values, source_record, source_indices, pair_bucket, _, repr_values in chunks:
                        width = int(values.numel())
                        positive_mask = positive_all[offset : offset + width]
                        negative_mask = negative_all[offset : offset + width]
                        offset += width
                        unselected_mask = ~(positive_mask | negative_mask)

                        if (
                            case_probe_due
                            and source_record.prompt_uid != target_prompt_uid
                            and source_record.response_token_ids is not None
                        ):
                            positive_local = torch.nonzero(positive_mask, as_tuple=False).squeeze(-1)
                            negative_local = torch.nonzero(negative_mask, as_tuple=False).squeeze(-1)
                            for polarity, local_indices in (
                                ("supportive", positive_local),
                                ("competing", negative_local),
                            ):
                                if local_indices.numel() == 0:
                                    continue
                                candidate_values = values.index_select(0, local_indices)
                                relative_index = (
                                    int(torch.argmax(candidate_values).item())
                                    if polarity == "supportive"
                                    else int(torch.argmin(candidate_values).item())
                                )
                                local_index = int(local_indices[relative_index].item())
                                source_index = int(source_indices[local_index].item())
                                score = float(values[local_index].detach().item())
                                raw_score = float(raw_values[local_index].detach().item())
                                DataParallelPPOActor._gradient_mcpo_offer_case(
                                    self,
                                    case_candidates,
                                    {
                                        "scope": scope_name,
                                        "polarity": polarity,
                                        "score": score,
                                        "raw_score": raw_score,
                                        "score_mode": self.gradient_mcpo_score_mode,
                                        "target_record": target_record,
                                        "source_record": source_record,
                                        "target_index": int(target_index),
                                        "source_index": source_index,
                                    },
                                )

                        if (
                            token_case_enabled
                            and case_probe_due
                            and scope_name == "cross"
                            and target_record.probe_token_factors
                            and target_index in target_record.probe_token_factors
                            and source_record.probe_token_factors
                            and source_record.prompt_uid != target_prompt_uid
                        ):
                            for polarity, local_mask in (
                                ("supportive", positive_mask),
                                ("competing", negative_mask),
                            ):
                                for local_index in torch.nonzero(local_mask, as_tuple=False).flatten().tolist():
                                    source_index = int(source_indices[local_index].item())
                                    if source_index not in source_record.probe_token_factors:
                                        continue
                                    candidate = {
                                        "scope": scope_name,
                                        "polarity": polarity,
                                        "score": float(values[local_index].detach().item()),
                                        "score_mode": self.gradient_mcpo_score_mode,
                                        "target_record": target_record,
                                        "source_record": source_record,
                                        "target_index": int(target_index),
                                        "source_index": source_index,
                                    }
                                    key = (target_record.uid, int(target_index), polarity)
                                    previous = token_case_candidates.get(key)
                                    if previous is None or (
                                        candidate["score"] > previous["score"]
                                        if polarity == "supportive"
                                        else candidate["score"] < previous["score"]
                                    ):
                                        token_case_candidates[key] = candidate

                        positives = values[positive_mask]
                        negatives = values[negative_mask]
                        raw_positives = raw_values[positive_mask]
                        raw_negatives = raw_values[negative_mask]
                        if scope_name == "in" and source_record.prompt_uid != target_prompt_uid:
                            if positives.numel():
                                in_cross_prompt_positive_anchors.add((row, int(target_index)))
                            if negatives.numel():
                                in_cross_prompt_negative_anchors.add((row, int(target_index)))
                        if positives.numel():
                            positive_source_uids.add(source_record.uid)
                        if negatives.numel():
                            negative_source_uids.add(source_record.uid)
                        if semantic_tokens is not None and repr_values is not None and not gate_mode:
                            repr_pos = repr_values[positive_mask]
                            repr_neg = repr_values[negative_mask]
                            positive_by_target[target_index].extend(repr_pos.unbind())
                            negative_by_target[target_index].extend(repr_neg.unbind())
                            repr_positive_values.extend(repr_pos.detach().unbind())
                            repr_negative_values.extend(repr_neg.detach().unbind())
                        elif readout_rows is not None and not gate_mode:
                            # Reattach only pairs selected by the stopped mining scores.
                            activated = positive_mask | negative_mask
                            chosen = source_indices[activated]
                            if chosen.numel():
                                logits = torch.stack([
                                    sparse_readout_dot(readout_rows[row][target_index], source_record.readout_rows[i])
                                    for i in chosen.tolist()
                                ])
                                if self.gradient_mcpo_score_mode == "cosine":
                                    denominator = (
                                        segment_norms[row, target_index] * source_record.readout_norms[chosen]
                                    )
                                    logits = (logits / denominator.clamp_min(1e-12)).clamp(-1.0, 1.0)
                                positive_by_target[target_index].extend(logits[positive_mask[activated]].unbind())
                                negative_by_target[target_index].extend(logits[negative_mask[activated]].unbind())
                        else:
                            positive_by_target[target_index].extend(positives.unbind())
                            negative_by_target[target_index].extend(negatives.unbind())
                        if track_selected_labels:
                            signed_values = values[positive_mask | negative_mask].detach()
                            mass_by_target[target_index][0].extend(signed_values.clamp_min(0).unbind())
                            mass_by_target[target_index][1].extend((-signed_values).clamp_min(0).unbind())
                        else:
                            mass_by_target[target_index][0].extend(positives.detach().unbind())
                            mass_by_target[target_index][1].extend((-negatives.detach()).unbind())
                        pair_bucket["positive"].extend(positives.detach().unbind())
                        pair_bucket["negative"].extend((-negatives.detach()).unbind())
                        positive_values.extend(positives.detach().unbind())
                        raw_positive_values.extend(raw_positives.detach().unbind())
                        scope_positive_values[scope_name].extend(positives.detach().unbind())
                        scope_negative_values[scope_name].extend(negatives.detach().unbind())
                        negative_values.extend(negatives.detach().unbind())
                        raw_negative_values.extend(raw_negatives.detach().unbind())
                        relation_counts[f"{scope_name}_positive"] += int(positives.numel())
                        relation_counts[f"{scope_name}_negative"] += int(negatives.numel())
                        relation_counts[f"{scope_name}_unselected"] += int(unselected_mask.sum().item())
                        pair_count = int(positives.numel() + negatives.numel())
                        if source_record.prompt_uid == target_prompt_uid:
                            relation_counts["same_prompt"] += pair_count
                        else:
                            relation_counts["different_prompt"] += pair_count
                        source_lengths = source_record.segment_lengths.to(
                            device=token_sketches.device
                        ).index_select(0, source_indices)
                        target_length = float(partition.segment_lengths[row, target_index].item())
                        relation_lengths.extend(
                            0.5 * (target_length + float(length.item()))
                            for length in source_lengths[positive_mask | negative_mask]
                        )

                for target_index in valid_target_indices.tolist():
                    positives = positive_by_target[target_index]
                    negatives = negative_by_target[target_index]
                    if gate_mode:
                        # Measurement-only usage: convert the signed relation mass of
                        # this segment into a constant PG-update modulation. The
                        # asymmetry ratio (P - N) / (P + N) is scale-free, so weak
                        # cosine magnitudes do not shrink the gate; only genuinely
                        # balanced (cancelling) relations stay neutral. The weight
                        # lies in (1 - beta, 1 + beta) by construction.
                        if positives or negatives:
                            pos_mass = float(torch.stack(positives).sum().item()) if positives else 0.0
                            neg_mass = float((-torch.stack(negatives)).sum().item()) if negatives else 0.0
                            asymmetry = (pos_mass - neg_mass) / (pos_mass + neg_mass + 1e-12)
                            gate_weights[row, target_index] = 1.0 + self.gradient_mcpo_gate_beta * asymmetry
                            gate_asymmetries.append(asymmetry)
                    elif positives and negatives:
                        logit_scale = scales_by_target.get(target_index)
                        anchor_loss = multi_positive_contrastive_loss(
                            positives, negatives, self.gradient_mcpo_temperature, logit_scale,
                            polarity_terms=scope_polarity_terms[scope_name] if scope_polarity_terms is not None else None,
                        )
                        if logit_scale is not None:
                            applied_logit_scales.append(logit_scale)
                            selected_logit_magnitudes.append(
                                torch.stack([v.detach() for v in positives + negatives]).abs().mean()
                                / (logit_scale * self.gradient_mcpo_temperature)
                            )
                        if anchor_loss is not None:
                            scope_losses[scope_name].append(anchor_loss)
                            relation_counts[f"{scope_name}_active"] += 1
                            if track_selected_labels:
                                negative_softmax_masses.append(-torch.expm1(-anchor_loss.detach()))
                                active_pair_counts["positive"].append(len(positives))
                                active_pair_counts["negative"].append(len(negatives))
                    elif positives:
                        relation_counts[f"{scope_name}_only_positive"] += 1
                    elif negatives:
                        relation_counts[f"{scope_name}_only_negative"] += 1
                    else:
                        relation_counts["inactive"] += 1
                        relation_counts[f"{scope_name}_inactive"] += 1
                    positive_mass_values, negative_mass_values = mass_by_target[target_index]
                    if positive_mass_values or negative_mass_values:
                        positive_mass = (
                            torch.stack(positive_mass_values).sum()
                            if positive_mass_values
                            else token_sketches.new_zeros(())
                        )
                        negative_mass = (
                            torch.stack(negative_mass_values).sum()
                            if negative_mass_values
                            else token_sketches.new_zeros(())
                        )
                        cancellation = (
                            1.0
                            - (positive_mass - negative_mass).abs()
                            / (positive_mass + negative_mass + 1e-12)
                        )
                        cancellation_values.append(cancellation)
                        scope_cancellation_values[scope_name].append(cancellation)

        cross_loss_sum = torch.stack(scope_losses["cross"]).sum() if scope_losses["cross"] else zero
        in_loss_sum = torch.stack(scope_losses["in"]).sum() if scope_losses["in"] else zero
        cross_loss = cross_loss_sum / max(len(scope_losses["cross"]), 1)
        in_loss = in_loss_sum / max(len(scope_losses["in"]), 1)
        total_loss = self.gradient_mcpo_cross_weight * cross_loss + self.gradient_mcpo_in_weight * in_loss
        if polarity_probe is not None and scope_polarity_terms is not None:
            positive_term, negative_term = zero, zero
            for scope, weight in (("cross", self.gradient_mcpo_cross_weight), ("in", self.gradient_mcpo_in_weight)):
                if scope_polarity_terms[scope]:
                    positive_terms, negative_terms = zip(*scope_polarity_terms[scope], strict=True)
                    positive_term = positive_term + weight * torch.stack(positive_terms).mean()
                    negative_term = negative_term + weight * torch.stack(negative_terms).mean()
            polarity_probe.extend((positive_term, negative_term))
        for record in current_records:
            self._gradient_mcpo_bank.add(record)
        gate_token_weights = None
        if gate_mode and gate_weights is not None:
            # Expand per-segment modulations to per-token PG weights; tokens outside
            # any segment keep weight 1 (they are masked out of the PG loss anyway).
            segment_gate = gate_weights.gather(1, partition.segment_ids.clamp_min(0))
            gate_token_weights = torch.where(
                partition.segment_ids.ge(0), segment_gate, torch.ones_like(segment_gate)
            )
        case_records_logged = (
            DataParallelPPOActor._emit_gradient_mcpo_cases(self, case_candidates)
            if case_probe_due else 0
        )
        token_triplets_logged = (
            DataParallelPPOActor._emit_gradient_mcpo_token_triplet(self, list(token_case_candidates.values()))
            if token_case_enabled and case_probe_due else 0
        )
        # A probe can be due on the first microbatch before that shard has a
        # decodable cross-prompt source. Mark the step complete only after an
        # actual emission so later microbatches in the same update may retry.
        if case_records_logged > 0 or token_triplets_logged > 0:
            self._gradient_mcpo_case_last_step = self._gradient_mcpo_update_step

        positive_mean = torch.stack(positive_values).mean().item() if positive_values else 0.0
        negative_mean = torch.stack(negative_values).mean().item() if negative_values else 0.0
        raw_positive_mean = torch.stack(raw_positive_values).mean().item() if raw_positive_values else 0.0
        raw_negative_mean = torch.stack(raw_negative_values).mean().item() if raw_negative_values else 0.0
        supportive_mass = torch.stack(positive_values).sum().item() if positive_values else 0.0
        competing_mass = torch.stack([-value for value in negative_values]).sum().item() if negative_values else 0.0
        total_relations = len(positive_values) + len(negative_values)

        def _metric_sum(values: list[torch.Tensor], negate: bool = False) -> float:
            if not values:
                return 0.0
            result = torch.stack(values).sum()
            return float((-result if negate else result).item())

        def _metric_mean(values: list[torch.Tensor]) -> float:
            return float(torch.stack(values).mean().item()) if values else 0.0

        def _metric_quantile(values: list[torch.Tensor], quantile: float) -> float:
            if not values:
                return 0.0
            return float(torch.quantile(torch.stack(values).float(), quantile).item())

        interaction_tensors = []
        if positive_values:
            interaction_tensors.append(torch.stack(positive_values))
        if negative_values:
            interaction_tensors.append(torch.stack(negative_values))
        interaction_std = (
            float(torch.cat(interaction_tensors).std(unbiased=False).item()) if interaction_tensors else 0.0
        )
        raw_interaction_tensors = []
        if raw_positive_values:
            raw_interaction_tensors.append(torch.stack(raw_positive_values))
        if raw_negative_values:
            raw_interaction_tensors.append(torch.stack(raw_negative_values))
        raw_interaction_std = (
            float(torch.cat(raw_interaction_tensors).std(unbiased=False).item())
            if raw_interaction_tensors
            else 0.0
        )
        score_abs_mean = _metric_mean([value.abs() for value in score_values])
        raw_score_abs_mean = _metric_mean([value.abs() for value in raw_score_values])
        scope_supportive_mass = {
            scope: _metric_sum(scope_positive_values[scope]) for scope in ("cross", "in")
        }
        scope_competing_mass = {
            scope: _metric_sum(scope_negative_values[scope], negate=True) for scope in ("cross", "in")
        }
        scope_cancellation = {
            scope: _metric_mean(scope_cancellation_values[scope]) for scope in ("cross", "in")
        }
        scope_anchor_totals = {
            scope: sum(
                relation_counts[f"{scope}_{suffix}"]
                for suffix in ("active", "only_positive", "only_negative", "inactive")
            )
            for scope in ("cross", "in")
        }
        scope_relation_totals = {
            scope: relation_counts[f"{scope}_positive"] + relation_counts[f"{scope}_negative"]
            for scope in ("cross", "in")
        }
        prompt_relation_total = relation_counts["same_prompt"] + relation_counts["different_prompt"]
        valid_segment_lengths = partition.segment_lengths[partition.segment_valid].float()
        valid_segment_norms = segment_norms[segment_valid]
        valid_mass = retained_probability_mass[response_mask]
        finite_thresholds = partition.thresholds[torch.isfinite(partition.thresholds)]
        selected_cutpoints = int(partition.selected_cutpoint_counts.sum().item())
        candidate_cutpoints = int(partition.candidate_counts.sum().item())
        bank_memory_bytes = (
            sum(record.payload_bytes for record in self._gradient_mcpo_bank.records(self._gradient_mcpo_update_step))
            if (readout_rows is not None or semantic_tokens is not None)
            else self._gradient_mcpo_bank.segment_count * self.gradient_mcpo_sketch_dim * 2
        )
        metrics.update(
            {
                "actor/mcpo_loss": float(total_loss.detach().item()),
                "actor/mcpo_weighted_loss": float(self.gradient_mcpo_coef * total_loss.detach().item()),
                "actor/mcpo_cross_loss": float(cross_loss.detach().item()),
                "actor/mcpo_in_loss": float(in_loss.detach().item()),
                "actor/mcpo_cross_loss_sum": float(cross_loss_sum.detach().item()),
                "actor/mcpo_in_loss_sum": float(in_loss_sum.detach().item()),
                "actor/mcpo_positive_interaction": float(positive_mean),
                "actor/mcpo_negative_interaction": float(negative_mean),
                "actor/mcpo_interaction_margin": float(positive_mean - negative_mean),
                "actor/mcpo_raw_positive_interaction": float(raw_positive_mean),
                "actor/mcpo_raw_negative_interaction": float(raw_negative_mean),
                "actor/mcpo_raw_interaction_margin": float(raw_positive_mean - raw_negative_mean),
                "actor/mcpo_raw_interaction_std": raw_interaction_std,
                "actor/mcpo_score_abs_mean": score_abs_mean,
                "actor/mcpo_raw_score_abs_mean": raw_score_abs_mean,
                "actor/mcpo_score_over_temperature_abs_mean": float(
                    score_abs_mean / self.gradient_mcpo_temperature
                ),
                "actor/mcpo_selected_relation_ratio": float(total_relations / max(pair_scores, 1)),
                "actor/mcpo_supportive_mass": float(supportive_mass),
                "actor/mcpo_competing_mass": float(competing_mass),
                "actor/mcpo_cancellation_ratio": float(torch.stack(cancellation_values).mean().item())
                if cancellation_values
                else 0.0,
                "actor/mcpo_positive_relation_ratio": float(len(positive_values) / max(total_relations, 1)),
                "actor/mcpo_cross_positive_relation_ratio": float(
                    relation_counts["cross_positive"] / max(scope_relation_totals["cross"], 1)
                ),
                "actor/mcpo_in_positive_relation_ratio": float(
                    relation_counts["in_positive"] / max(scope_relation_totals["in"], 1)
                ),
                "actor/mcpo_different_prompt_relation_ratio": float(
                    relation_counts["different_prompt"] / max(prompt_relation_total, 1)
                ),
                "actor/mcpo_case_records_logged": float(case_records_logged),
                "actor/mcpo_cross_positive_relations": float(relation_counts["cross_positive"]),
                "actor/mcpo_cross_supportive_mass": scope_supportive_mass["cross"],
                "actor/mcpo_cross_competing_mass": scope_competing_mass["cross"],
                "actor/mcpo_cross_cancellation_ratio": scope_cancellation["cross"],
                "actor/mcpo_in_supportive_mass": scope_supportive_mass["in"],
                "actor/mcpo_in_competing_mass": scope_competing_mass["in"],
                "actor/mcpo_in_cancellation_ratio": scope_cancellation["in"],
                "actor/mcpo_interaction_std": interaction_std,
                "actor/mcpo_positive_interaction_p10": _metric_quantile(positive_values, 0.10),
                "actor/mcpo_positive_interaction_p50": _metric_quantile(positive_values, 0.50),
                "actor/mcpo_positive_interaction_p90": _metric_quantile(positive_values, 0.90),
                "actor/mcpo_negative_interaction_p10": _metric_quantile(negative_values, 0.10),
                "actor/mcpo_negative_interaction_p50": _metric_quantile(negative_values, 0.50),
                "actor/mcpo_negative_interaction_p90": _metric_quantile(negative_values, 0.90),
                "actor/mcpo_cross_anchor_coverage": float(relation_counts["cross_active"] / max(scope_anchor_totals["cross"], 1)),
                "actor/mcpo_in_anchor_coverage": float(relation_counts["in_active"] / max(scope_anchor_totals["in"], 1)),
                "actor/mcpo_cross_positive_anchor_coverage": float((relation_counts["cross_active"] + relation_counts["cross_only_positive"]) / max(scope_anchor_totals["cross"], 1)),
                "actor/mcpo_in_cross_prompt_positive_anchor_coverage": float(len(in_cross_prompt_positive_anchors) / max(scope_anchor_totals["in"], 1)),
                "actor/mcpo_in_cross_prompt_negative_anchor_coverage": float(len(in_cross_prompt_negative_anchors) / max(scope_anchor_totals["in"], 1)),
                "actor/mcpo_cross_negative_anchor_coverage": float((relation_counts["cross_active"] + relation_counts["cross_only_negative"]) / max(scope_anchor_totals["cross"], 1)),
                "actor/mcpo_in_positive_anchor_coverage": float((relation_counts["in_active"] + relation_counts["in_only_positive"]) / max(scope_anchor_totals["in"], 1)),
                "actor/mcpo_in_negative_anchor_coverage": float((relation_counts["in_active"] + relation_counts["in_only_negative"]) / max(scope_anchor_totals["in"], 1)),
                "actor/mcpo_cross_negative_relations": float(relation_counts["cross_negative"]),
                "actor/mcpo_cross_unselected_relations": float(relation_counts["cross_unselected"]),
                "actor/mcpo_in_positive_relations": float(relation_counts["in_positive"]),
                "actor/mcpo_in_negative_relations": float(relation_counts["in_negative"]),
                "actor/mcpo_in_unselected_relations": float(relation_counts["in_unselected"]),
                "actor/mcpo_cross_active_anchors": float(relation_counts["cross_active"]),
                "actor/mcpo_in_active_anchors": float(relation_counts["in_active"]),
                "actor/mcpo_cross_only_positive_anchors": float(relation_counts["cross_only_positive"]),
                "actor/mcpo_cross_only_negative_anchors": float(relation_counts["cross_only_negative"]),
                "actor/mcpo_in_only_positive_anchors": float(relation_counts["in_only_positive"]),
                "actor/mcpo_in_only_negative_anchors": float(relation_counts["in_only_negative"]),
                "actor/mcpo_inactive_anchors": float(relation_counts["inactive"]),
                "actor/mcpo_same_prompt_relations": float(relation_counts["same_prompt"]),
                "actor/mcpo_different_prompt_relations": float(relation_counts["different_prompt"]),
                "actor/mcpo_candidate_responses": float(candidate_responses),
                "actor/mcpo_current_candidate_responses": float(current_candidate_responses),
                "actor/mcpo_bank_candidate_responses": float(bank_candidate_responses),
                "actor/mcpo_candidate_segments": float(candidate_segments),
                "actor/mcpo_unique_candidate_responses": float(len(candidate_use_counts)),
                "actor/mcpo_candidate_max_reuse_ratio": float(
                    max(candidate_use_counts.values(), default=0) / max(sum(candidate_use_counts.values()), 1)
                ),
                "actor/mcpo_positive_source_responses": float(len(positive_source_uids)),
                "actor/mcpo_negative_source_responses": float(len(negative_source_uids)),
                "actor/mcpo_pair_scores": float(pair_scores),
                "actor/mcpo_segments_per_response": float(partition.segment_valid.sum(dim=-1).float().mean().item()),
                "actor/mcpo_segment_length_mean": float(valid_segment_lengths.mean().item())
                if valid_segment_lengths.numel()
                else 0.0,
                "actor/mcpo_segment_length_std": float(valid_segment_lengths.std(unbiased=False).item())
                if valid_segment_lengths.numel()
                else 0.0,
                "actor/mcpo_segment_length_max": float(valid_segment_lengths.max().item())
                if valid_segment_lengths.numel()
                else 0.0,
                "actor/mcpo_candidate_cutpoints": float(candidate_cutpoints),
                "actor/mcpo_selected_cutpoints": float(selected_cutpoints),
                "actor/mcpo_cutpoint_retention_rate": float(selected_cutpoints / max(candidate_cutpoints, 1)),
                "actor/mcpo_cutpoint_threshold": float(finite_thresholds.mean().item())
                if finite_thresholds.numel()
                else 0.0,
                "actor/mcpo_boundary_score_mean": float(
                    partition.boundary_score_sum.sum().item() / max(selected_cutpoints, 1)
                ),
                "actor/mcpo_active_token_ratio": float(active_tokens.float().mean().item()),
                "actor/mcpo_empty_think_filtered_ratio": float(empty_think_filtered_ratio),
                "actor/mcpo_reasoning_token_ratio": float(reasoning_token_ratio),
                "actor/mcpo_segment_sketch_norm": float(valid_segment_norms.mean().item())
                if valid_segment_norms.numel()
                else 0.0,
                "actor/mcpo_bank_responses": float(self._gradient_mcpo_bank.size),
                "actor/mcpo_bank_segments": float(self._gradient_mcpo_bank.segment_count),
                "actor/mcpo_bank_domains": float(self._gradient_mcpo_bank.domain_count),
                "actor/mcpo_bank_age_mean": float(np.mean(bank_ages)) if bank_ages else 0.0,
                "actor/mcpo_bank_age_max": float(max(bank_ages)) if bank_ages else 0.0,
                "actor/mcpo_source_age_zero_ratio": float(
                    np.mean(np.asarray(bank_ages) == 0) if bank_ages else 0.0
                ),
                "actor/mcpo_source_age_le2_ratio": float(
                    np.mean(np.asarray(bank_ages) <= 2) if bank_ages else 0.0
                ),
                "actor/mcpo_source_age_gt2_ratio": float(
                    np.mean(np.asarray(bank_ages) > 2) if bank_ages else 0.0
                ),
                "actor/mcpo_bank_memory_mb": float(bank_memory_bytes / (1024**2)),
                "actor/mcpo_sparse_probability_mass": float(valid_mass.mean().item())
                if valid_mass.numel()
                else 0.0,
                "actor/mcpo_gate_mode": 1.0 if gate_mode else 0.0,
                "actor/mcpo_gate_beta": float(self.gradient_mcpo_gate_beta) if gate_mode else 0.0,
                "actor/mcpo_gate_asymmetry_mean": float(np.mean(gate_asymmetries))
                if gate_asymmetries
                else 0.0,
                "actor/mcpo_gate_asymmetry_abs_mean": float(np.mean(np.abs(gate_asymmetries)))
                if gate_asymmetries
                else 0.0,
                "actor/mcpo_gate_weight_mean": float(
                    gate_token_weights[response_mask.bool()].mean().item()
                )
                if gate_mode and gate_token_weights is not None and response_mask.any()
                else 1.0,
                "actor/mcpo_gate_weight_std": float(
                    gate_token_weights[response_mask.bool()].std(unbiased=False).item()
                )
                if gate_mode and gate_token_weights is not None and int(response_mask.sum()) > 1
                else 0.0,
                "actor/mcpo_gate_weight_min": float(
                    gate_token_weights[response_mask.bool()].min().item()
                )
                if gate_mode and gate_token_weights is not None and response_mask.any()
                else 1.0,
                "actor/mcpo_gate_weight_max": float(
                    gate_token_weights[response_mask.bool()].max().item()
                )
                if gate_mode and gate_token_weights is not None and response_mask.any()
                else 1.0,
                "actor/mcpo_gated_token_fraction": float(
                    gate_token_weights[response_mask.bool()].ne(1.0).float().mean().item()
                )
                if gate_mode and gate_token_weights is not None and response_mask.any()
                else 0.0,
            }
        )
        if relation_lengths:
            metrics["actor/mcpo_relation_length_mean"] = float(np.mean(relation_lengths))
        if selected_logit_magnitudes:
            metrics["actor/mcpo_selected_logits_abs_mean"] = torch.stack(selected_logit_magnitudes).mean().item()
            metrics["actor/mcpo_anchor_logit_scale_mean"] = torch.stack(applied_logit_scales).mean().item()
        if split_readout:
            metrics["actor/mcpo_reference_pairs"] = float(sum(values.numel() for values in reference_agreements))
            if reference_agreements:
                metrics["actor/mcpo_reference_sign_agreement"] = torch.cat(reference_agreements).mean().item()
        if label_agreements:
            metrics["actor/mcpo_training_label_sign_agreement"] = torch.cat(label_agreements).mean().item()
        if negative_softmax_masses:
            metrics["actor/mcpo_negative_softmax_mass_mean"] = torch.stack(negative_softmax_masses).mean().item()
            for polarity, counts in active_pair_counts.items():
                if counts:
                    metrics[f"actor/mcpo_{polarity}_pairs_per_active_anchor"] = float(np.mean(counts))
        if repr_positive_values or repr_negative_values:
            repr_pos_mean = _metric_mean(repr_positive_values)
            repr_neg_mean = _metric_mean(repr_negative_values)
            metrics["actor/mcpo_repr_positive_sim"] = repr_pos_mean
            metrics["actor/mcpo_repr_negative_sim"] = repr_neg_mean
            metrics["actor/mcpo_repr_sim_margin"] = float(repr_pos_mean - repr_neg_mean)
        for domain_tensor in torch.unique(source_ids.detach()).tolist():
            domain = int(domain_tensor)
            rows = source_ids.eq(domain)
            response_count = max(int(rows.sum().item()), 1)
            if domain not in range(5):
                continue
            domain_partition_segments = int(partition.segment_valid[rows].sum().item())
            domain_active_segments = int(segment_valid[rows].sum().item())
            domain_candidates = int(partition.candidate_counts[rows].sum().item())
            domain_selected = int(partition.selected_cutpoint_counts[rows].sum().item())
            domain_response_mask = response_mask[rows]
            domain_retained_mass = retained_probability_mass[rows][domain_response_mask]
            prefix = f"actor/mcpo_domain_{domain}"
            metrics[f"{prefix}_partition_segments"] = float(domain_partition_segments)
            metrics[f"{prefix}_active_segments"] = float(domain_active_segments)
            metrics[f"{prefix}_segments_per_response"] = float(domain_partition_segments / response_count)
            metrics[f"{prefix}_active_segment_ratio"] = float(
                domain_active_segments / max(domain_partition_segments, 1)
            )
            metrics[f"{prefix}_cutpoint_retention_rate"] = float(
                domain_selected / max(domain_candidates, 1)
            )
            metrics[f"{prefix}_active_token_ratio"] = float(
                active_tokens[rows].sum().item() / max(domain_response_mask.sum().item(), 1)
            )
            metrics[f"{prefix}_sparse_probability_mass"] = float(
                domain_retained_mass.mean().item() if domain_retained_mass.numel() else 0.0
            )
        for (target_domain, source_domain), values in domain_pair_values.items():
            positive = values["positive"]
            negative = values["negative"]
            positive_mass = torch.stack(positive).sum().item() if positive else 0.0
            negative_mass = torch.stack(negative).sum().item() if negative else 0.0
            prefix = f"actor/mcpo_domain_pair_{target_domain}_{source_domain}"
            if target_domain not in range(5) or source_domain not in range(5):
                continue
            metrics[f"{prefix}_positive_relations"] = float(len(positive))
            metrics[f"{prefix}_negative_relations"] = float(len(negative))
            metrics[f"{prefix}_supportive_mass"] = float(positive_mass)
            metrics[f"{prefix}_competing_mass"] = float(negative_mass)
            metrics[f"{prefix}_cancellation"] = float(
                1.0 - abs(positive_mass - negative_mass) / max(positive_mass + negative_mass, 1e-12)
            )

        if profile_start is not None:
            torch.cuda.synchronize(token_sketches.device)
            metrics["actor/mcpo_loss_compute_ms"] = float((time.perf_counter() - profile_start) * 1000.0)
        if readout_rows is None:
            metrics["actor/mcpo_pair_score_estimated_flops"] = float(2 * pair_scores * self.gradient_mcpo_sketch_dim)
        else:
            for scope, count in scope_pair_counts.items():
                metrics[f"actor/mcpo_{scope}_zero_raw_pairs"] = float(zero_pair_counts[scope])
                metrics[f"actor/mcpo_{scope}_scored_pairs"] = float(count)
        sketch_ms = float(getattr(self, "_gradient_mcpo_last_sketch_ms", 0.0))
        metrics["actor/mcpo_sketch_compute_ms"] = sketch_ms
        metrics["actor/mcpo_sketch_graph_memory_mb"] = float(
            getattr(self, "_gradient_mcpo_last_sketch_memory_mb", 0.0)
        )
        metrics["actor/mcpo_total_compute_ms"] = sketch_ms + metrics["actor/mcpo_loss_compute_ms"]
        return (None if gate_mode else total_loss), metrics, gate_token_weights

    def _compute_atomic_mcpo_loss(
        self,
        model_inputs: dict[str, Any],
        current_topk_ids: torch.Tensor,
        current_topk_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Scope-balanced token-level contrastive reverse KL."""
        zero = current_topk_logits.sum() * 0.0
        same_scope_weight = float(getattr(self, "atomic_mcpo_same_scope_weight", 1.0))
        cross_scope_weight = float(getattr(self, "atomic_mcpo_cross_scope_weight", 1.0))
        v18_compat = bool(getattr(self, "atomic_mcpo_v18_compat", False))
        unpaired_cross_positive_weight = float(
            getattr(self, "atomic_mcpo_unpaired_cross_positive_weight", 0.2)
        )
        unpaired_positive_weight = float(
            getattr(
                self,
                "atomic_mcpo_unpaired_positive_weight",
                getattr(self, "atomic_mcpo_unpaired_cross_positive_weight", 0.2),
            )
        )
        unpaired_negative_weight = float(
            getattr(self, "atomic_mcpo_unpaired_negative_weight", 0.1)
        )
        unpaired_negative_margin = float(
            getattr(self, "atomic_mcpo_unpaired_negative_margin", 0.02)
        )
        required = (
            "mcpo_event_anchor_positions",
            "mcpo_event_polarities",
            "mcpo_event_teacher_ids",
            "mcpo_event_teacher_logprobs",
            "mcpo_event_weights",
            "mcpo_event_is_core",
            "mcpo_event_is_cross",
        )
        zero_metrics = {
            "actor/mcpo_loss": 0.0,
            "actor/mcpo_weighted_loss": 0.0,
            "actor/mcpo_valid_anchor_tokens": 0.0,
            "actor/mcpo_core_anchor_tokens": 0.0,
            "actor/mcpo_context_anchor_tokens": 0.0,
            "actor/mcpo_teacher_events": 0.0,
            "actor/mcpo_position_weight_sum": 0.0,
            "actor/mcpo_positive_rkl": 0.0,
            "actor/mcpo_negative_rkl": 0.0,
            "actor/mcpo_rkl_margin": 0.0,
            "actor/mcpo_group_positive_distance": 0.0,
            "actor/mcpo_group_negative_distance": 0.0,
            "actor/mcpo_group_margin": 0.0,
            "actor/mcpo_group_margin_positive_rate": 0.0,
            "actor/mcpo_positive_teachers_per_anchor": 0.0,
            "actor/mcpo_negative_teachers_per_anchor": 0.0,
            "actor/mcpo_positive_effective_teachers": 0.0,
            "actor/mcpo_negative_effective_teachers": 0.0,
            "actor/mcpo_same_loss": 0.0,
            "actor/mcpo_cross_loss": 0.0,
            "actor/mcpo_same_weighted_loss": 0.0,
            "actor/mcpo_cross_weighted_loss": 0.0,
            "actor/mcpo_same_valid_anchor_tokens": 0.0,
            "actor/mcpo_cross_valid_anchor_tokens": 0.0,
            "actor/mcpo_same_teacher_events": 0.0,
            "actor/mcpo_cross_teacher_events": 0.0,
            "actor/mcpo_same_positive_rkl": 0.0,
            "actor/mcpo_same_negative_rkl": 0.0,
            "actor/mcpo_same_rkl_margin": 0.0,
            "actor/mcpo_cross_positive_rkl": 0.0,
            "actor/mcpo_cross_negative_rkl": 0.0,
            "actor/mcpo_cross_rkl_margin": 0.0,
            "actor/mcpo_same_group_positive_distance": 0.0,
            "actor/mcpo_same_group_negative_distance": 0.0,
            "actor/mcpo_same_group_margin": 0.0,
            "actor/mcpo_same_group_margin_positive_rate": 0.0,
            "actor/mcpo_same_positive_teachers_per_anchor": 0.0,
            "actor/mcpo_same_negative_teachers_per_anchor": 0.0,
            "actor/mcpo_same_positive_effective_teachers": 0.0,
            "actor/mcpo_same_negative_effective_teachers": 0.0,
            "actor/mcpo_cross_group_positive_distance": 0.0,
            "actor/mcpo_cross_group_negative_distance": 0.0,
            "actor/mcpo_cross_group_margin": 0.0,
            "actor/mcpo_cross_group_margin_positive_rate": 0.0,
            "actor/mcpo_cross_positive_teachers_per_anchor": 0.0,
            "actor/mcpo_cross_negative_teachers_per_anchor": 0.0,
            "actor/mcpo_cross_positive_effective_teachers": 0.0,
            "actor/mcpo_cross_negative_effective_teachers": 0.0,
            "actor/mcpo_unpaired_positive_loss": 0.0,
            "actor/mcpo_unpaired_negative_loss": 0.0,
            "actor/mcpo_unpaired_positive_anchor_tokens": 0.0,
            "actor/mcpo_unpaired_negative_anchor_tokens": 0.0,
            "actor/mcpo_unpaired_positive_teacher_events": 0.0,
            "actor/mcpo_unpaired_negative_teacher_events": 0.0,
            "actor/mcpo_unpaired_negative_margin_active_rate": 0.0,
            "actor/mcpo_same_unpaired_positive_anchor_tokens": 0.0,
            "actor/mcpo_same_unpaired_negative_anchor_tokens": 0.0,
            "actor/mcpo_cross_unpaired_positive_loss": 0.0,
            "actor/mcpo_cross_unpaired_positive_weighted_loss": 0.0,
            "actor/mcpo_cross_unpaired_positive_anchor_tokens": 0.0,
            "actor/mcpo_cross_unpaired_positive_teacher_events": 0.0,
            "actor/mcpo_cross_unpaired_negative_anchor_tokens": 0.0,
            "actor/mcpo_cross_unpaired_negative_teacher_events": 0.0,
            "actor/mcpo_active_scope_count": 0.0,
            "actor/mcpo_active_microbatch": 0.0,
            "actor/mcpo_same_active_microbatch": 0.0,
            "actor/mcpo_cross_active_microbatch": 0.0,
            "actor/mcpo_coef": self.atomic_mcpo_coef,
            "actor/mcpo_v18_compat": float(v18_compat),
            "actor/mcpo_same_scope_weight": same_scope_weight,
            "actor/mcpo_cross_scope_weight": cross_scope_weight,
            "actor/mcpo_unpaired_positive_weight": unpaired_positive_weight,
            "actor/mcpo_unpaired_negative_weight": unpaired_negative_weight,
            "actor/mcpo_unpaired_negative_margin": unpaired_negative_margin,
            "actor/mcpo_unpaired_cross_positive_weight": unpaired_positive_weight,
            "actor/mcpo_temperature": self.atomic_mcpo_temperature,
            "actor/mcpo_topk": float(self.atomic_mcpo_topk),
        }
        if any(key not in model_inputs for key in required):
            return zero, zero_metrics

        scope_losses: dict[bool, list[torch.Tensor]] = {False: [], True: []}
        scope_weights: dict[bool, list[torch.Tensor]] = {False: [], True: []}
        scope_positive_distances: dict[bool, list[torch.Tensor]] = {False: [], True: []}
        scope_negative_distances: dict[bool, list[torch.Tensor]] = {False: [], True: []}
        scope_group_positive_distances: dict[bool, list[torch.Tensor]] = {False: [], True: []}
        scope_group_negative_distances: dict[bool, list[torch.Tensor]] = {False: [], True: []}
        scope_positive_teacher_counts: dict[bool, list[torch.Tensor]] = {False: [], True: []}
        scope_negative_teacher_counts: dict[bool, list[torch.Tensor]] = {False: [], True: []}
        scope_positive_effective_teachers: dict[bool, list[torch.Tensor]] = {False: [], True: []}
        scope_negative_effective_teachers: dict[bool, list[torch.Tensor]] = {False: [], True: []}
        scope_event_counts = {False: 0, True: 0}
        scope_anchor_counts = {False: 0, True: 0}
        unpaired_positive_losses: dict[bool, list[torch.Tensor]] = {False: [], True: []}
        unpaired_negative_losses: dict[bool, list[torch.Tensor]] = {False: [], True: []}
        unpaired_anchor_counts: dict[bool, dict[str, int]] = {
            False: {"positive": 0, "negative": 0},
            True: {"positive": 0, "negative": 0},
        }
        unpaired_event_counts: dict[bool, dict[str, int]] = {
            False: {"positive": 0, "negative": 0},
            True: {"positive": 0, "negative": 0},
        }
        unpaired_negative_margin_active: list[torch.Tensor] = []
        valid_anchor_keys: set[tuple[int, int]] = set()
        core_anchor_count = 0
        context_anchor_count = 0
        device = current_topk_logits.device
        dtype = current_topk_logits.dtype
        floor_probability = self.atomic_mcpo_smoothing / float(self.atomic_mcpo_vocab_size)

        for row in range(current_topk_logits.size(0)):
            positions_np = model_inputs["mcpo_event_anchor_positions"][row]
            polarities_np = model_inputs["mcpo_event_polarities"][row]
            teacher_ids_np = model_inputs["mcpo_event_teacher_ids"][row]
            teacher_logprobs_np = model_inputs["mcpo_event_teacher_logprobs"][row]
            weights_np = model_inputs["mcpo_event_weights"][row]
            is_core_np = model_inputs["mcpo_event_is_core"][row]
            is_cross_np = model_inputs["mcpo_event_is_cross"][row]
            if positions_np is None or teacher_ids_np is None or len(positions_np) == 0:
                continue

            positions = torch.as_tensor(np.asarray(positions_np, dtype=np.int64), device=device, dtype=torch.long)
            polarities = torch.as_tensor(np.asarray(polarities_np, dtype=np.bool_), device=device, dtype=torch.bool)
            teacher_ids = torch.as_tensor(np.asarray(teacher_ids_np, dtype=np.int64), device=device, dtype=torch.long)
            teacher_logprobs = torch.as_tensor(
                np.asarray(teacher_logprobs_np, dtype=np.float32), device=device, dtype=dtype
            )
            event_weights = torch.as_tensor(
                np.asarray(weights_np, dtype=np.float32), device=device, dtype=torch.float32
            )
            event_is_core = torch.as_tensor(
                np.asarray(is_core_np, dtype=np.bool_), device=device, dtype=torch.bool
            )
            event_is_cross = torch.as_tensor(
                np.asarray(is_cross_np, dtype=np.bool_), device=device, dtype=torch.bool
            )
            valid = (positions >= 0) & (positions < current_topk_logits.size(1))
            if not bool(valid.any()):
                continue
            positions = positions[valid]
            polarities = polarities[valid]
            teacher_ids = teacher_ids[valid]
            teacher_logprobs = teacher_logprobs[valid]
            event_weights = event_weights[valid]
            event_is_core = event_is_core[valid]
            event_is_cross = event_is_cross[valid]

            student_ids = current_topk_ids[row, positions]
            student_logprobs = torch.log_softmax(current_topk_logits[row, positions].float(), dim=-1)
            teacher_logprobs = torch.log_softmax(teacher_logprobs.float(), dim=-1)
            matches = teacher_ids.unsqueeze(-1).eq(student_ids.unsqueeze(1))
            matched_teacher_logprobs = torch.where(
                matches,
                teacher_logprobs.unsqueeze(-1),
                torch.full((), float("-inf"), device=device, dtype=torch.float32),
            ).amax(dim=1)
            teacher_probability = (
                (1.0 - self.atomic_mcpo_smoothing) * matched_teacher_logprobs.exp() + floor_probability
            )
            student_probability = student_logprobs.exp()
            distances = (
                student_probability * (student_logprobs - teacher_probability.clamp_min(1e-30).log())
            ).sum(dim=-1)

            for anchor_position in torch.unique(positions):
                position_group = positions.eq(anchor_position)
                for is_cross in (False, True):
                    scope_group = position_group & event_is_cross.eq(is_cross)
                    positive = scope_group & polarities
                    negative = scope_group & ~polarities
                    has_positive = bool(positive.any())
                    has_negative = bool(negative.any())
                    if not has_positive and not has_negative:
                        continue
                    if has_positive and not has_negative:
                        if v18_compat:
                            if not is_cross or unpaired_cross_positive_weight <= 0.0:
                                continue
                            active_positive_weight = unpaired_cross_positive_weight
                        else:
                            if unpaired_positive_weight <= 0.0:
                                continue
                            active_positive_weight = unpaired_positive_weight
                        positive_logits = -distances[positive] / self.atomic_mcpo_temperature
                        positive_count = positive.sum().to(torch.float32)
                        group_positive_distance = -self.atomic_mcpo_temperature * (
                            torch.logsumexp(positive_logits, dim=0) - positive_count.log()
                        )
                        positive_compatibility = torch.softmax(positive_logits, dim=0)
                        positive_effective_teachers = torch.exp(
                            -(positive_compatibility * positive_compatibility.clamp_min(1e-30).log()).sum()
                        )
                        positive_support = event_weights[positive].amax().clamp_min(1e-8)
                        scope_losses[is_cross].append(
                            active_positive_weight * group_positive_distance
                        )
                        scope_weights[is_cross].append(positive_support)
                        scope_positive_distances[is_cross].append(distances[positive])
                        scope_positive_teacher_counts[is_cross].append(positive_count)
                        scope_positive_effective_teachers[is_cross].append(
                            positive_effective_teachers
                        )
                        unpaired_positive_losses[is_cross].append(group_positive_distance)
                        unpaired_anchor_counts[is_cross]["positive"] += 1
                        unpaired_event_counts[is_cross]["positive"] += int(positive.sum().item())
                        scope_anchor_counts[is_cross] += 1
                        scope_event_counts[is_cross] += int(positive.sum().item())
                        valid_anchor_keys.add((row, int(anchor_position.item())))
                        is_core_position = bool(event_is_core[positive].any())
                        core_anchor_count += int(is_core_position)
                        context_anchor_count += int(not is_core_position)
                        continue
                    if has_negative and not has_positive:
                        if v18_compat or unpaired_negative_weight <= 0.0:
                            continue
                        negative_logits = -distances[negative] / self.atomic_mcpo_temperature
                        negative_count = negative.sum().to(torch.float32)
                        group_negative_distance = -self.atomic_mcpo_temperature * (
                            torch.logsumexp(negative_logits, dim=0) - negative_count.log()
                        )
                        negative_compatibility = torch.softmax(negative_logits, dim=0)
                        negative_effective_teachers = torch.exp(
                            -(negative_compatibility * negative_compatibility.clamp_min(1e-30).log()).sum()
                        )
                        raw_negative_loss = torch.relu(
                            group_negative_distance.new_tensor(unpaired_negative_margin)
                            - group_negative_distance
                        )
                        negative_support = event_weights[negative].amax().clamp_min(1e-8)
                        scope_losses[is_cross].append(unpaired_negative_weight * raw_negative_loss)
                        scope_weights[is_cross].append(negative_support)
                        scope_negative_distances[is_cross].append(distances[negative])
                        scope_negative_teacher_counts[is_cross].append(negative_count)
                        scope_negative_effective_teachers[is_cross].append(
                            negative_effective_teachers
                        )
                        unpaired_negative_losses[is_cross].append(raw_negative_loss)
                        unpaired_negative_margin_active.append(
                            group_negative_distance.lt(unpaired_negative_margin).to(torch.float32)
                        )
                        unpaired_anchor_counts[is_cross]["negative"] += 1
                        unpaired_event_counts[is_cross]["negative"] += int(negative.sum().item())
                        scope_anchor_counts[is_cross] += 1
                        scope_event_counts[is_cross] += int(negative.sum().item())
                        valid_anchor_keys.add((row, int(anchor_position.item())))
                        is_core_position = bool(event_is_core[negative].any())
                        core_anchor_count += int(is_core_position)
                        context_anchor_count += int(not is_core_position)
                        continue
                    logits = -distances[scope_group] / self.atomic_mcpo_temperature
                    positive_logits = -distances[positive] / self.atomic_mcpo_temperature
                    negative_logits = -distances[negative] / self.atomic_mcpo_temperature
                    position_loss = torch.logsumexp(logits, dim=0) - torch.logsumexp(positive_logits, dim=0)
                    positive_count = positive.sum().to(torch.float32)
                    negative_count = negative.sum().to(torch.float32)
                    group_positive_distance = -self.atomic_mcpo_temperature * (
                        torch.logsumexp(positive_logits, dim=0) - positive_count.log()
                    )
                    group_negative_distance = -self.atomic_mcpo_temperature * (
                        torch.logsumexp(negative_logits, dim=0) - negative_count.log()
                    )
                    positive_compatibility = torch.softmax(positive_logits, dim=0)
                    negative_compatibility = torch.softmax(negative_logits, dim=0)
                    positive_effective_teachers = torch.exp(
                        -(positive_compatibility * positive_compatibility.clamp_min(1e-30).log()).sum()
                    )
                    negative_effective_teachers = torch.exp(
                        -(negative_compatibility * negative_compatibility.clamp_min(1e-30).log()).sum()
                    )
                    positive_support = event_weights[positive].amax()
                    negative_support = event_weights[negative].amax()
                    position_weight = torch.minimum(positive_support, negative_support).clamp_min(1e-8)
                    scope_losses[is_cross].append(position_loss)
                    scope_weights[is_cross].append(position_weight)
                    scope_positive_distances[is_cross].append(distances[positive])
                    scope_negative_distances[is_cross].append(distances[negative])
                    scope_group_positive_distances[is_cross].append(group_positive_distance)
                    scope_group_negative_distances[is_cross].append(group_negative_distance)
                    scope_positive_teacher_counts[is_cross].append(positive_count)
                    scope_negative_teacher_counts[is_cross].append(negative_count)
                    scope_positive_effective_teachers[is_cross].append(positive_effective_teachers)
                    scope_negative_effective_teachers[is_cross].append(negative_effective_teachers)
                    scope_anchor_counts[is_cross] += 1
                    scope_event_counts[is_cross] += int(scope_group.sum().item())
                    valid_anchor_keys.add((row, int(anchor_position.item())))
                    is_core_position = bool(event_is_core[positive].any()) and bool(event_is_core[negative].any())
                    core_anchor_count += int(is_core_position)
                    context_anchor_count += int(not is_core_position)

        branch_loss_values: dict[bool, torch.Tensor] = {}
        for is_cross in (False, True):
            if not scope_losses[is_cross]:
                continue
            losses = torch.stack(scope_losses[is_cross])
            weights = torch.stack(scope_weights[is_cross])
            branch_loss = (losses * weights).sum() / weights.sum().clamp_min(1e-8)
            branch_loss_values[is_cross] = branch_loss

        if not branch_loss_values:
            return zero, zero_metrics

        scope_scales = {
            False: same_scope_weight,
            True: cross_scope_weight,
        }
        loss = sum(
            scope_scales[is_cross] * branch_loss
            for is_cross, branch_loss in branch_loss_values.items()
        ).to(dtype=dtype)
        active_scope_count = len(branch_loss_values)
        all_positive_values = [value for scope in scope_positive_distances.values() for value in scope]
        all_negative_values = [value for scope in scope_negative_distances.values() for value in scope]
        positive_mean = torch.cat(all_positive_values).mean() if all_positive_values else zero.float()
        negative_mean = torch.cat(all_negative_values).mean() if all_negative_values else zero.float()
        rkl_margin = negative_mean - positive_mean if all_negative_values else zero.float()
        all_group_positive = [value for scope in scope_group_positive_distances.values() for value in scope]
        all_group_negative = [value for scope in scope_group_negative_distances.values() for value in scope]
        all_group_margins = [negative - positive for positive, negative in zip(all_group_positive, all_group_negative)]
        group_positive_mean = torch.stack(all_group_positive).mean() if all_group_positive else zero.float()
        group_negative_mean = torch.stack(all_group_negative).mean() if all_group_negative else zero.float()
        group_margin_mean = torch.stack(all_group_margins).mean() if all_group_margins else zero.float()
        group_margin_positive_rate = (
            torch.stack([margin.gt(0).to(torch.float32) for margin in all_group_margins]).mean()
            if all_group_margins else zero.float()
        )
        all_positive_counts = [value for scope in scope_positive_teacher_counts.values() for value in scope]
        all_negative_counts = [value for scope in scope_negative_teacher_counts.values() for value in scope]
        all_positive_effective = [value for scope in scope_positive_effective_teachers.values() for value in scope]
        all_negative_effective = [value for scope in scope_negative_effective_teachers.values() for value in scope]
        total_weight = sum(
            float(torch.stack(values).sum().detach().item())
            for values in scope_weights.values()
            if values
        )
        all_unpaired_positive_losses = [
            value for values in unpaired_positive_losses.values() for value in values
        ]
        all_unpaired_negative_losses = [
            value for values in unpaired_negative_losses.values() for value in values
        ]
        unpaired_positive_mean = (
            torch.stack(all_unpaired_positive_losses).mean()
            if all_unpaired_positive_losses else zero.float()
        )
        unpaired_negative_mean = (
            torch.stack(all_unpaired_negative_losses).mean()
            if all_unpaired_negative_losses else zero.float()
        )
        unpaired_margin_active_rate = (
            torch.stack(unpaired_negative_margin_active).mean()
            if unpaired_negative_margin_active else zero.float()
        )
        metrics = dict(zero_metrics)
        metrics.update({
            "actor/mcpo_loss": float(loss.detach().item()),
            "actor/mcpo_weighted_loss": float(self.atomic_mcpo_coef * loss.detach().item()),
            "actor/mcpo_valid_anchor_tokens": float(len(valid_anchor_keys)),
            "actor/mcpo_core_anchor_tokens": float(core_anchor_count),
            "actor/mcpo_context_anchor_tokens": float(context_anchor_count),
            "actor/mcpo_teacher_events": float(sum(scope_event_counts.values())),
            "actor/mcpo_position_weight_sum": total_weight,
            "actor/mcpo_positive_rkl": float(positive_mean.detach().item()),
            "actor/mcpo_negative_rkl": float(negative_mean.detach().item()),
            "actor/mcpo_rkl_margin": float((negative_mean - positive_mean).detach().item()),
            "actor/mcpo_group_positive_distance": float(group_positive_mean.detach().item()),
            "actor/mcpo_group_negative_distance": float(group_negative_mean.detach().item()),
            "actor/mcpo_group_margin": float(group_margin_mean.detach().item()),
            "actor/mcpo_group_margin_positive_rate": float(group_margin_positive_rate.detach().item()),
            "actor/mcpo_positive_teachers_per_anchor": float(torch.stack(all_positive_counts).mean().detach().item()) if all_positive_counts else 0.0,
            "actor/mcpo_negative_teachers_per_anchor": float(torch.stack(all_negative_counts).mean().detach().item()) if all_negative_counts else 0.0,
            "actor/mcpo_positive_effective_teachers": float(torch.stack(all_positive_effective).mean().detach().item()) if all_positive_effective else 0.0,
            "actor/mcpo_negative_effective_teachers": float(torch.stack(all_negative_effective).mean().detach().item()) if all_negative_effective else 0.0,
            "actor/mcpo_unpaired_positive_loss": float(unpaired_positive_mean.detach().item()),
            "actor/mcpo_unpaired_negative_loss": float(unpaired_negative_mean.detach().item()),
            "actor/mcpo_unpaired_positive_anchor_tokens": float(
                sum(counts["positive"] for counts in unpaired_anchor_counts.values())
            ),
            "actor/mcpo_unpaired_negative_anchor_tokens": float(
                sum(counts["negative"] for counts in unpaired_anchor_counts.values())
            ),
            "actor/mcpo_unpaired_positive_teacher_events": float(
                sum(counts["positive"] for counts in unpaired_event_counts.values())
            ),
            "actor/mcpo_unpaired_negative_teacher_events": float(
                sum(counts["negative"] for counts in unpaired_event_counts.values())
            ),
            "actor/mcpo_unpaired_negative_margin_active_rate": float(
                unpaired_margin_active_rate.detach().item()
            ),
            "actor/mcpo_same_unpaired_positive_anchor_tokens": float(
                unpaired_anchor_counts[False]["positive"]
            ),
            "actor/mcpo_same_unpaired_negative_anchor_tokens": float(
                unpaired_anchor_counts[False]["negative"]
            ),
            "actor/mcpo_cross_unpaired_positive_anchor_tokens": float(
                unpaired_anchor_counts[True]["positive"]
            ),
            "actor/mcpo_cross_unpaired_positive_teacher_events": float(
                unpaired_event_counts[True]["positive"]
            ),
            "actor/mcpo_cross_unpaired_negative_anchor_tokens": float(
                unpaired_anchor_counts[True]["negative"]
            ),
            "actor/mcpo_cross_unpaired_negative_teacher_events": float(
                unpaired_event_counts[True]["negative"]
            ),
            "actor/mcpo_active_scope_count": float(active_scope_count),
            "actor/mcpo_active_microbatch": 1.0,
        })
        for is_cross, name in ((False, "same"), (True, "cross")):
            if is_cross not in branch_loss_values:
                continue
            branch_loss = branch_loss_values[is_cross]
            branch_positive = torch.cat(scope_positive_distances[is_cross]).mean() if scope_positive_distances[is_cross] else zero.float()
            branch_negative = torch.cat(scope_negative_distances[is_cross]).mean() if scope_negative_distances[is_cross] else zero.float()
            branch_scale = self.atomic_mcpo_coef * scope_scales[is_cross]
            scope_unpaired_positive = (
                torch.stack(unpaired_positive_losses[is_cross]).mean()
                if unpaired_positive_losses[is_cross] else zero.float()
            )
            scope_unpaired_negative = (
                torch.stack(unpaired_negative_losses[is_cross]).mean()
                if unpaired_negative_losses[is_cross] else zero.float()
            )
            metrics.update({
                f"actor/mcpo_{name}_loss": float(branch_loss.detach().item()),
                f"actor/mcpo_{name}_active_microbatch": 1.0,
                f"actor/mcpo_{name}_weighted_loss": float(branch_scale * branch_loss.detach().item()),
                f"actor/mcpo_{name}_valid_anchor_tokens": float(scope_anchor_counts[is_cross]),
                f"actor/mcpo_{name}_teacher_events": float(scope_event_counts[is_cross]),
                f"actor/mcpo_{name}_positive_rkl": float(branch_positive.detach().item()),
                f"actor/mcpo_{name}_negative_rkl": float(branch_negative.detach().item()),
                f"actor/mcpo_{name}_rkl_margin": float((branch_negative - branch_positive).detach().item()),
                f"actor/mcpo_{name}_unpaired_positive_loss": float(
                    scope_unpaired_positive.detach().item()
                ),
                f"actor/mcpo_{name}_unpaired_negative_loss": float(
                    scope_unpaired_negative.detach().item()
                ),
                f"actor/mcpo_{name}_unpaired_positive_anchor_tokens": float(
                    unpaired_anchor_counts[is_cross]["positive"]
                ),
                f"actor/mcpo_{name}_unpaired_negative_anchor_tokens": float(
                    unpaired_anchor_counts[is_cross]["negative"]
                ),
            })
            if scope_group_positive_distances[is_cross]:
                branch_group_positive = torch.stack(scope_group_positive_distances[is_cross])
                branch_group_negative = torch.stack(scope_group_negative_distances[is_cross])
                branch_group_margin = branch_group_negative - branch_group_positive
                metrics.update({
                    f"actor/mcpo_{name}_group_positive_distance": float(branch_group_positive.mean().detach().item()),
                    f"actor/mcpo_{name}_group_negative_distance": float(branch_group_negative.mean().detach().item()),
                    f"actor/mcpo_{name}_group_margin": float(branch_group_margin.mean().detach().item()),
                    f"actor/mcpo_{name}_group_margin_positive_rate": float(branch_group_margin.gt(0).to(torch.float32).mean().detach().item()),
                    f"actor/mcpo_{name}_positive_teachers_per_anchor": float(torch.stack(scope_positive_teacher_counts[is_cross]).mean().detach().item()),
                    f"actor/mcpo_{name}_negative_teachers_per_anchor": float(torch.stack(scope_negative_teacher_counts[is_cross]).mean().detach().item()),
                    f"actor/mcpo_{name}_positive_effective_teachers": float(torch.stack(scope_positive_effective_teachers[is_cross]).mean().detach().item()),
                    f"actor/mcpo_{name}_negative_effective_teachers": float(torch.stack(scope_negative_effective_teachers[is_cross]).mean().detach().item()),
                })
        return loss, metrics

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def compute_log_prob(self, data: DataProto, calculate_entropy=False) -> torch.Tensor:
        """Compute the log probability of the responses given input_ids, attention_mask and position_ids

        Args:
            data (DataProto): a DataProto containing keys

                ``input_ids``: tensor of shape [batch_size, sequence_length]. torch.int64. Note that input_ids is the
                concatenation of prompt and response. Note that ``sequence_length = prompt_length + response_length``.

                ``attention_mask``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``position_ids``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``responses``:  tensor of shape [batch_size, response_length]. torch.int64.

        Returns:
            torch.Tensor: the log_prob tensor
        """
        # set to eval
        self.actor_module.eval()

        micro_batch_size = data.meta_info["micro_batch_size"]
        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error
        use_dynamic_bsz = data.meta_info["use_dynamic_bsz"]
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()
        select_keys = ["responses", "input_ids", "attention_mask", "position_ids"]
        non_tensor_select_keys = ["multi_modal_inputs"] if has_multi_modal_inputs else []

        data = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)

        if use_dynamic_bsz:
            max_token_len = data.meta_info["max_token_len"] * self.ulysses_sequence_parallel_size
            micro_batches, batch_idx_list = prepare_dynamic_batch(data, max_token_len=max_token_len)
        else:
            micro_batches = data.split(micro_batch_size)

        log_probs_lst = []
        entropy_lst = []
        for micro_batch in micro_batches:
            micro_batch = micro_batch.to(get_device_id())
            model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
            with torch.no_grad():
                entropy, log_probs = self._forward_micro_batch(
                    model_inputs, temperature=temperature, calculate_entropy=calculate_entropy
                )
            log_probs_lst.append(log_probs)
            if calculate_entropy:
                entropy_lst.append(entropy)

        log_probs = torch.concat(log_probs_lst, dim=0)
        entropys = None
        if calculate_entropy:
            entropys = torch.concat(entropy_lst, dim=0)

        if use_dynamic_bsz:
            log_probs = restore_dynamic_batch(log_probs, batch_idx_list)
            if calculate_entropy:
                entropys = restore_dynamic_batch(entropys, batch_idx_list)

        return log_probs, entropys


    def compute_sequence_representations(self, data: DataProto) -> torch.Tensor:
        """Compute sequence-level representation vectors (embedding layer) for val t-SNE.

        This path intentionally uses root actor forward + hooks to avoid direct access to
        potentially sharded embedding parameters under FSDP.

        Args:
            data: DataProto with input_ids (or prompts+responses), attention_mask, position_ids,
                  responses, and response_mask (or attention_mask to derive it).

        Returns:
            Tensor of shape (batch_size, hidden_size), L2-normalized.
        """
        self.actor_module.eval()
        data = data.to(get_device_id())
        batch = data.batch
        if "input_ids" not in batch:
            batch["input_ids"] = torch.cat([batch["prompts"], batch["responses"]], dim=1)
        if "response_mask" not in batch:
            rl = batch["responses"].size(1)
            batch["response_mask"] = batch["attention_mask"][:, -rl:]
        if "position_ids" not in batch:
            seq_len = batch["input_ids"].size(1)
            batch["position_ids"] = (
                torch.arange(seq_len, device=batch["input_ids"].device, dtype=torch.long)
                .unsqueeze(0)
                .expand(batch["input_ids"].size(0), -1)
            )

        micro_batch_size = data.meta_info.get("micro_batch_size", 1)
        select_keys = ["input_ids", "attention_mask", "position_ids", "responses", "response_mask"]
        data = data.select(batch_keys=select_keys)
        micro_batches = data.split(micro_batch_size)

        reprs = []
        with torch.no_grad():
            for micro_batch in micro_batches:
                micro_batch = micro_batch.to(get_device_id())
                seq_repr = self._compute_sequence_repr_via_forward(
                    micro_batch=micro_batch.batch,
                    rep_kind="embed",
                )
                reprs.append(seq_repr.to(torch.float32))
        return torch.cat(reprs, dim=0)

    def _get_backbone_for_hidden_states(self):
        """Return the transformer backbone (no lm_head) to avoid OOM when only hidden_states are needed."""
        module = getattr(self.actor_module, "module", self.actor_module)
        return getattr(module, "model", module)

    def _get_repr_hook_module(self, rep_kind: str):
        module = getattr(self.actor_module, "module", self.actor_module)
        if rep_kind == "embed":
            embed_mod = module.get_input_embeddings()
            if embed_mod is None:
                raise RuntimeError("Cannot get input embedding module for representation extraction")
            return embed_mod
        if rep_kind == "last_layer":
            backbone = getattr(module, "model", None)
            if backbone is not None:
                for norm_name in ("norm", "final_layernorm", "ln_f"):
                    norm_mod = getattr(backbone, norm_name, None)
                    if norm_mod is not None:
                        return norm_mod
            lm_head = getattr(module, "lm_head", None)
            if lm_head is None and hasattr(module, "get_output_embeddings"):
                lm_head = module.get_output_embeddings()
            if lm_head is None:
                raise RuntimeError("Cannot get final-layer hook module for representation extraction")
            return lm_head
        raise ValueError(f"Unknown rep_kind: {rep_kind}")

    def _compute_sequence_repr_via_forward(
        self,
        micro_batch,
        rep_kind: str,
        pool: str = "mean",
        normalize: bool = True,
    ) -> torch.Tensor:
        """Run root actor forward and capture token representations with hooks.

        rep_kind:
            - "embed": capture input embedding outputs.
            - "last_layer": capture lm_head inputs (final hidden states before projection).
        pool:
            - "mean": masked mean over response tokens (default).
            - "last_token": last non-padding response token (MDC-MCPO / doc-aligned).
        """
        response_length = micro_batch["responses"].size(-1)
        multi_modal_inputs = {}
        if "multi_modal_inputs" in micro_batch.keys():
            from verl.utils.model import extract_multi_modal_inputs

            multi_modal_inputs = extract_multi_modal_inputs(micro_batch["multi_modal_inputs"])

        input_ids = micro_batch["input_ids"]
        batch_size, seqlen = input_ids.shape
        attention_mask = micro_batch["attention_mask"]
        position_ids = micro_batch["position_ids"]

        if position_ids.dim() == 3:  # qwen2vl mrope
            position_ids = position_ids.transpose(0, 1)  # (bsz, 4, seqlen) -> (4, bsz, seqlen)

        captured = {}
        hook_module = self._get_repr_hook_module(rep_kind)

        def _capture_hook(_module, hook_inputs, hook_output):
            if rep_kind == "last_layer":
                hidden = hook_output
                if isinstance(hidden, tuple):
                    hidden = hidden[0]
                if hidden is None or not isinstance(hidden, (torch.Tensor, DTensor)):
                    hidden = hook_inputs[0] if isinstance(hook_inputs, tuple) and len(hook_inputs) > 0 else hook_inputs
            else:
                hidden = hook_output
                if isinstance(hidden, tuple):
                    hidden = hidden[0]
            if isinstance(hidden, DTensor):
                # Keep local shard by default to avoid accidental all-gather shape expansion
                # (commonly x world_size / x sp_size), which can break backward in meta loss.
                if self.meta_repr_dtensor_replicate:
                    placements = [Replicate() for _ in hidden.placements]
                    hidden = hidden.redistribute(device_mesh=hidden.device_mesh, placements=placements)
                hidden = hidden.to_local()
                if hasattr(hidden, "wait"):
                    hidden = hidden.wait()
            captured["hidden"] = hidden

        hook_handle = hook_module.register_forward_hook(_capture_hook)
        try:
            with torch.autocast(device_type=self.device_name, dtype=self.param_dtype):
                if self.use_remove_padding:
                    input_ids_rmpad, indices, cu_seqlens, *_ = unpad_input(
                        input_ids.unsqueeze(-1), attention_mask
                    )  # input_ids_rmpad (total_nnz, ...)
                    input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

                    if position_ids.dim() == 3:
                        position_ids_rmpad = (
                            index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices)
                            .transpose(0, 1)
                            .unsqueeze(1)
                        )  # (4, bsz, seqlen) -> (4, 1, bsz * seqlen)
                    else:
                        position_ids_rmpad = index_first_axis(
                            rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices
                        ).transpose(0, 1)

                    is_mask_all_zero = attention_mask.sum() == 0
                    if is_mask_all_zero:
                        input_ids_rmpad = torch.zeros(
                            (1, self.ulysses_sequence_parallel_size),
                            device=input_ids.device,
                            dtype=input_ids.dtype,
                        )
                        if position_ids.dim() == 3:
                            position_ids_rmpad = torch.zeros(
                                (position_ids.shape[0], 1, self.ulysses_sequence_parallel_size),
                                device=position_ids.device,
                                dtype=position_ids.dtype,
                            )
                        else:
                            position_ids_rmpad = torch.zeros(
                                (1, self.ulysses_sequence_parallel_size),
                                device=position_ids.device,
                                dtype=position_ids.dtype,
                            )

                    if "image_bound" in multi_modal_inputs:
                        from verl.utils.dataset.vision_utils import process_multi_modal_inputs_for_minicpmo

                        multi_modal_inputs = process_multi_modal_inputs_for_minicpmo(
                            input_ids, attention_mask, position_ids, cu_seqlens, multi_modal_inputs
                        )

                    if self.use_ulysses_sp:
                        is_vlm_model = hasattr(
                            getattr(self.actor_module, "module", self.actor_module).config, "vision_config"
                        )
                        if is_vlm_model:
                            input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad(
                                input_ids_rmpad,
                                position_ids_rmpad=position_ids_rmpad,
                                sp_size=self.ulysses_sequence_parallel_size,
                            )
                        else:
                            input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                                input_ids_rmpad,
                                position_ids_rmpad=position_ids_rmpad,
                                sp_size=self.ulysses_sequence_parallel_size,
                            )
                    else:
                        pad_size = 0

                    extra_args = {}
                    if self.use_fused_kernels:
                        extra_args["temperature"] = 1.0
                        extra_args["return_dict"] = True

                    self.actor_module(
                        input_ids=input_ids_rmpad,
                        attention_mask=None,
                        position_ids=position_ids_rmpad,
                        **multi_modal_inputs,
                        use_cache=False,
                        **extra_args,
                    )

                    hidden_rmpad = captured.get("hidden", None)
                    if hidden_rmpad is None:
                        raise RuntimeError("Forward hook did not capture hidden states")
                    if hidden_rmpad.dim() == 3 and hidden_rmpad.size(0) == 1:
                        hidden_rmpad = hidden_rmpad.squeeze(0)
                    elif hidden_rmpad.dim() > 2:
                        hidden_rmpad = hidden_rmpad.reshape(-1, hidden_rmpad.shape[-1])

                    expected_nnz = int(indices.numel())
                    current_nnz = int(hidden_rmpad.size(0))
                    if self.use_ulysses_sp and current_nnz < expected_nnz:
                        hidden_rmpad = gather_outputs_and_unpad(
                            hidden_rmpad,
                            gather_dim=0,
                            unpad_dim=0,
                            padding_size=pad_size,
                        )
                        current_nnz = int(hidden_rmpad.size(0))

                    # Align nnz to indices size in all cases. This prevents shape mismatch
                    # when hook tensor is unexpectedly gathered/sharded under distributed mode.
                    if current_nnz > expected_nnz:
                        logger.warning(
                            "repr hidden nnz (%d) > expected nnz (%d), trimming to expected size",
                            current_nnz,
                            expected_nnz,
                        )
                        hidden_rmpad = hidden_rmpad[:expected_nnz]
                        current_nnz = expected_nnz
                    elif current_nnz < expected_nnz:
                        logger.warning(
                            "repr hidden nnz (%d) < expected nnz (%d); padding zeros to match",
                            current_nnz,
                            expected_nnz,
                        )
                        pad_n = expected_nnz - current_nnz
                        pad = torch.zeros(
                            (pad_n, hidden_rmpad.shape[-1]),
                            dtype=hidden_rmpad.dtype,
                            device=hidden_rmpad.device,
                        )
                        hidden_rmpad = torch.cat([hidden_rmpad, pad], dim=0)

                    if is_mask_all_zero:
                        hidden_rmpad = hidden_rmpad[:0]

                    full_hidden = pad_input(
                        hidden_states=hidden_rmpad,
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                    hidden_resp = full_hidden[:, -response_length:, :]
                else:
                    extra_args = {}
                    if self.use_fused_kernels:
                        extra_args["temperature"] = 1.0
                        extra_args["return_dict"] = True

                    self.actor_module(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        **multi_modal_inputs,
                        use_cache=False,
                        **extra_args,
                    )

                    hidden = captured.get("hidden", None)
                    if hidden is None:
                        raise RuntimeError("Forward hook did not capture hidden states")
                    if hidden.dim() == 2:
                        hidden = hidden.unsqueeze(0)
                    hidden_resp = hidden[:, -response_length:, :]

            mask = micro_batch["response_mask"].unsqueeze(-1).to(hidden_resp.dtype)
            if pool == "last_token":
                lengths = mask.squeeze(-1).sum(dim=1).long()
                last_idx = (lengths - 1).clamp(min=0)
                batch_ar = torch.arange(hidden_resp.size(0), device=hidden_resp.device, dtype=torch.long)
                seq_repr = hidden_resp[batch_ar, last_idx]
            else:
                denom = mask.sum(dim=1).clamp(min=1.0)
                seq_repr = (hidden_resp * mask).sum(dim=1) / denom
            if normalize:
                return F.normalize(seq_repr, p=2, dim=-1)
            return seq_repr
        finally:
            hook_handle.remove()

    def _resolve_hidden_size(self) -> int:
        module = getattr(self.actor_module, "module", self.actor_module)
        config = getattr(module, "config", None)
        for key in ("hidden_size", "n_embd", "d_model", "dim"):
            value = getattr(config, key, None)
            if isinstance(value, int) and value > 0:
                return value

        embed_fn = getattr(module, "get_input_embeddings", None)
        embeddings = embed_fn() if callable(embed_fn) else None
        weight = getattr(embeddings, "weight", None)
        if weight is not None and weight.ndim >= 2:
            return int(weight.shape[-1])

        logger.warning("Cannot infer hidden size for sequence representation fallback; use 1")
        return 1

    def _safe_sequence_repr(self, responses: torch.Tensor) -> torch.Tensor:
        """Return deterministic fallback representation [batch_size, hidden_size]."""
        hidden_size = self._resolve_hidden_size()
        batch_size = responses.size(0)
        seq_repr = torch.zeros((batch_size, hidden_size), device=responses.device, dtype=torch.float32)
        seq_repr[:, 0] = 1.0
        return seq_repr

    def _compute_sequence_repr_from_log_prob(
        self,
        log_prob: torch.Tensor,
        response_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Build sequence repr from token log-probabilities using the current policy forward graph."""
        token_feat = log_prob.to(torch.float32)
        mask = response_mask.to(dtype=token_feat.dtype)
        if self.meta_max_tokens > 0 and token_feat.size(1) > self.meta_max_tokens:
            token_feat = token_feat[:, : self.meta_max_tokens]
            mask = mask[:, : self.meta_max_tokens]
        token_feat = token_feat * mask
        return F.normalize(token_feat, p=2, dim=-1)

    def compute_sequence_representations_log_prob(self, data: DataProto) -> torch.Tensor:
        """Compute sequence-level representation from response-token log probabilities."""
        self.actor_module.eval()
        data = data.to(get_device_id())
        batch = data.batch
        if "input_ids" not in batch:
            batch["input_ids"] = torch.cat([batch["prompts"], batch["responses"]], dim=1)
        if "response_mask" not in batch:
            rl = batch["responses"].size(1)
            batch["response_mask"] = batch["attention_mask"][:, -rl:]
        if "position_ids" not in batch:
            seq_len = batch["input_ids"].size(1)
            batch["position_ids"] = (
                torch.arange(seq_len, device=batch["input_ids"].device, dtype=torch.long)
                .unsqueeze(0)
                .expand(batch["input_ids"].size(0), -1)
            )

        micro_batch_size = data.meta_info.get("micro_batch_size", 1)
        temperature = float(data.meta_info.get("temperature", 1.0))
        select_keys = ["input_ids", "attention_mask", "position_ids", "responses", "response_mask"]
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()
        non_tensor_select_keys = ["multi_modal_inputs"] if has_multi_modal_inputs else []
        data = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)
        micro_batches = data.split(micro_batch_size)

        reprs = []
        with torch.no_grad():
            for micro_batch in micro_batches:
                micro_batch = micro_batch.to(get_device_id())
                model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
                _, log_prob = self._forward_micro_batch(
                    model_inputs,
                    temperature=temperature,
                    calculate_entropy=False,
                )
                seq_repr = self._compute_sequence_repr_from_log_prob(
                    log_prob=log_prob,
                    response_mask=model_inputs["response_mask"],
                )
                reprs.append(seq_repr.to(torch.float32))
        return torch.cat(reprs, dim=0)

    def compute_sequence_representations_last_layer(self, data: DataProto) -> torch.Tensor:
        """Compute sequence-level representation from the last transformer layer (semantic, contextual)."""
        self.actor_module.eval()
        data = data.to(get_device_id())
        batch = data.batch
        if "input_ids" not in batch:
            batch["input_ids"] = torch.cat([batch["prompts"], batch["responses"]], dim=1)
        if "response_mask" not in batch:
            rl = batch["responses"].size(1)
            batch["response_mask"] = batch["attention_mask"][:, -rl:]
        if "position_ids" not in batch:
            seq_len = batch["input_ids"].size(1)
            batch["position_ids"] = (
                torch.arange(seq_len, device=batch["input_ids"].device, dtype=torch.long)
                .unsqueeze(0)
                .expand(batch["input_ids"].size(0), -1)
            )

        micro_batch_size = data.meta_info.get("micro_batch_size", 1)
        select_keys = ["input_ids", "attention_mask", "position_ids", "responses", "response_mask"]
        data = data.select(batch_keys=select_keys)
        micro_batches = data.split(micro_batch_size)

        reprs = []
        with torch.no_grad():
            for micro_batch in micro_batches:
                micro_batch = micro_batch.to(get_device_id())
                seq_repr = self._compute_sequence_repr_via_forward(
                    micro_batch=micro_batch.batch,
                    rep_kind="last_layer",
                )
                reprs.append(seq_repr.to(torch.float32))
        return torch.cat(reprs, dim=0)

    def _get_root_actor_module(self) -> nn.Module:
        return getattr(self.actor_module, "module", self.actor_module)

    def _compute_flow_mcpo_log_z_tensor(
        self,
        prompt_repr: torch.Tensor,
        source_id: torch.Tensor,
    ) -> torch.Tensor:
        root_module = self._get_root_actor_module()
        source_embedding = getattr(root_module, "flow_mcpo_source_embedding", None)
        z_head = getattr(root_module, "flow_mcpo_z_head", None)
        if source_embedding is None or z_head is None:
            raise RuntimeError("Flow-MCPO calibration head is not initialized on actor module")

        prompt_repr = F.normalize(prompt_repr.to(dtype=torch.float32), p=2, dim=-1)
        source_id = source_id.to(device=prompt_repr.device, dtype=torch.long)

        max_sources = getattr(root_module, "flow_mcpo_max_sources", None)
        if isinstance(max_sources, int) and max_sources > 0:
            if torch.any(source_id < 0) or torch.any(source_id >= max_sources):
                raise ValueError(
                    f"Flow-MCPO source_id out of range [0, {max_sources}): "
                    f"min={int(source_id.min().item())}, max={int(source_id.max().item())}"
                )

        source_feat = source_embedding(source_id)
        calib_input = torch.cat([prompt_repr.to(dtype=source_feat.dtype), source_feat], dim=-1)
        log_z = z_head(calib_input)
        return log_z.to(dtype=torch.float32).reshape(-1)

    def _compute_flow_mcpo_log_z_tensor_inference(
        self,
        prompt_repr: torch.Tensor,
        source_id: torch.Tensor,
    ) -> torch.Tensor:
        """Inference-only log_z path for trainer-side scoring.

        Under FSDP (use_orig_params=False), directly touching newly-added modules can hit
        unmaterialized shard tensors. Materialize full params for this no-grad read path.
        """
        prompt_repr = prompt_repr.to(dtype=torch.float32)
        source_id = source_id.to(dtype=torch.long)

        if isinstance(self.actor_module, FSDP):
            summon_ctx = FSDP.summon_full_params(
                self.actor_module,
                recurse=True,
                rank0_only=False,
                writeback=False,
            )
        else:
            summon_ctx = nullcontext()

        lock_ctx = self._meta_fsdp_summon_lock if self._meta_fsdp_summon_lock is not None else nullcontext()
        with lock_ctx:
            with summon_ctx:
                return self._compute_flow_mcpo_log_z_tensor(prompt_repr=prompt_repr, source_id=source_id)

    def compute_flow_mcpo_log_z(self, data: DataProto) -> torch.Tensor:
        if not self.flow_mcpo_enable:
            raise RuntimeError("compute_flow_mcpo_log_z called while flow_mcpo_enable=False")

        self.actor_module.eval()
        data = data.to(get_device_id())
        batch = data.batch
        if "flow_mcpo_prompt_repr" not in batch or "source_id" not in batch:
            raise ValueError("Flow-MCPO log_z computation requires flow_mcpo_prompt_repr and source_id")

        micro_batch_size = int(data.meta_info.get("micro_batch_size", self.flow_mcpo_log_z_micro_batch_size))
        data = data.select(batch_keys=["flow_mcpo_prompt_repr", "source_id"])
        micro_batches = data.split(max(1, micro_batch_size))

        log_z_lst = []
        with torch.no_grad():
            for micro_batch in micro_batches:
                micro_batch = micro_batch.to(get_device_id())
                log_z = self._compute_flow_mcpo_log_z_tensor_inference(
                    prompt_repr=micro_batch.batch["flow_mcpo_prompt_repr"],
                    source_id=micro_batch.batch["source_id"],
                )
                log_z_lst.append(log_z.to(torch.float32))
        return torch.cat(log_z_lst, dim=0)

    def _compute_flow_mcpo_calibration_loss(self, model_inputs: dict[str, Any]) -> tuple[torch.Tensor | None, dict[str, float]]:
        if not self.flow_mcpo_enable:
            return None, {}
        required_keys = ("flow_mcpo_prompt_repr", "flow_mcpo_meta_target", "source_id")
        if any(k not in model_inputs for k in required_keys):
            return None, {}

        prompt_repr = model_inputs["flow_mcpo_prompt_repr"]
        source_id = model_inputs["source_id"]
        meta_target = model_inputs["flow_mcpo_meta_target"].to(device=prompt_repr.device, dtype=torch.float32)
        current_log_z = self._compute_flow_mcpo_log_z_tensor(prompt_repr=prompt_repr, source_id=source_id)
        z_loss = F.huber_loss(
            current_log_z,
            meta_target.detach(),
            reduction="mean",
            delta=self.flow_mcpo_z_huber_delta,
        )

        metrics = {
            "actor/flow_mcpo_z_loss": z_loss.detach().item(),
            "actor/flow_mcpo_log_z": current_log_z.detach().mean().item(),
            "actor/flow_mcpo_meta_target": meta_target.detach().mean().item(),
            "actor/flow_mcpo_abs_err": (current_log_z.detach() - meta_target.detach()).abs().mean().item(),
        }
        if "flow_mcpo_scale" in model_inputs:
            scale = model_inputs["flow_mcpo_scale"].to(dtype=torch.float32, device=prompt_repr.device)
            metrics["actor/flow_mcpo_scale"] = scale.detach().mean().item()
        if "flow_mcpo_log_z" in model_inputs:
            rollout_log_z = model_inputs["flow_mcpo_log_z"].to(dtype=torch.float32, device=prompt_repr.device)
            metrics["actor/flow_mcpo_log_z_drift"] = (current_log_z.detach() - rollout_log_z.detach()).abs().mean().item()
        return z_loss, metrics

    def _compute_causal_mcpo_aux_loss(
        self,
        model_inputs: dict[str, Any],
        log_prob: torch.Tensor,
        response_mask: torch.Tensor,
    ) -> tuple[torch.Tensor | None, dict[str, float]]:
        if not self.causal_mcpo_aux_enable:
            return None, {}
        if "causal_mcpo_confidence" not in model_inputs:
            return None, {}

        target_conf = model_inputs["causal_mcpo_confidence"].to(device=log_prob.device, dtype=torch.float32).reshape(-1)
        if target_conf.numel() != log_prob.size(0):
            raise ValueError(
                f"causal_mcpo_confidence size mismatch: expected {log_prob.size(0)}, got {target_conf.numel()}"
            )
        target_conf = target_conf.clamp(min=0.0, max=1.0).detach()

        token_mask = response_mask.to(device=log_prob.device, dtype=torch.float32)
        seq_len = token_mask.sum(dim=-1).clamp(min=1.0)
        seq_logit = (log_prob.to(torch.float32) * token_mask).sum(dim=-1) / seq_len
        pred_conf = torch.sigmoid(seq_logit)

        if self.causal_mcpo_aux_loss_type == "mse":
            aux_loss = F.mse_loss(pred_conf, target_conf, reduction="mean")
        else:
            aux_loss = F.binary_cross_entropy_with_logits(seq_logit, target_conf, reduction="mean")

        metrics = {
            "actor/causal_mcpo_aux_loss": aux_loss.detach().item(),
            "actor/causal_mcpo_conf_mean": target_conf.mean().item(),
            "actor/causal_mcpo_pred_mean": pred_conf.detach().mean().item(),
            "actor/causal_mcpo_seq_logit_mean": seq_logit.detach().mean().item(),
        }
        return aux_loss, metrics

    def _compute_mdc_mcpo_contrastive_loss(
        self,
        model_inputs: dict[str, Any],
        response_mask: torch.Tensor,
        precomputed_last_token_repr: torch.Tensor | None = None,
        mini_pool: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        detach_encoder: bool = False,
    ) -> tuple[torch.Tensor | None, dict[str, float]]:
        """Structured multi-domain contrastive loss (additive to policy loss; λ_n has no grad)."""
        t0 = time.perf_counter()
        if not self.mdc_mcpo_cl_enable:
            return None, {}
        root = self._get_root_actor_module()
        projector = getattr(root, "mdc_mcpo_projector", None)
        if projector is None:
            logger.warning("mdc_mcpo_projector is not initialized on the actor; skip MDC-MCPO contrastive loss.")
            return None, {}

        uid = model_inputs.get("uid")
        if uid is None:
            return None, {}
        if "source_id" not in model_inputs:
            return None, {}
        if "token_level_rewards" not in model_inputs:
            return None, {}

        if precomputed_last_token_repr is not None:
            h_raw = precomputed_last_token_repr
        else:
            micro_batch = self._prepare_meta_micro_batch(model_inputs, response_mask)
            h_raw = self._compute_sequence_repr_via_forward(
                micro_batch,
                rep_kind="last_layer",
                pool="last_token",
                normalize=False,
            )
        if detach_encoder:
            h_raw = h_raw.detach()
        h_det = h_raw.detach()
        h_det_norm = F.normalize(h_det, p=2, dim=-1)

        device = h_raw.device
        uid_anchor = as_torch_index(uid, device=device).reshape(-1).to(dtype=torch.long)
        sid_anchor = model_inputs["source_id"].to(device=device, dtype=torch.long).reshape(-1)
        if uid_anchor.numel() != h_raw.size(0) or sid_anchor.numel() != h_raw.size(0):
            return None, {}

        scores = model_inputs["token_level_rewards"].sum(dim=-1).to(device=device, dtype=torch.float32)
        pos_anchor = scores > self.mdc_mcpo_positive_reward_threshold

        # Build anchor embeddings (grad) and detached pool from CURRENT micro-batch only.
        projector_params = list(projector.parameters())
        proj_dtype = projector_params[0].dtype if projector_params else h_raw.dtype
        z_anchor = F.normalize(projector(h_raw.to(dtype=proj_dtype)), p=2, dim=-1).to(torch.float32)  # (B, d)
        pool_self_idx = model_inputs.get("mdc_mcpo_pool_index", None)
        if mini_pool is not None:
            z_pool, uid_pool, sid_pool, pos_pool = mini_pool
            z_pool = z_pool.to(device=device, dtype=torch.float32, non_blocking=True)
            uid_pool = uid_pool.to(device=device, dtype=torch.long, non_blocking=True)
            sid_pool = sid_pool.to(device=device, dtype=torch.long, non_blocking=True)
            pos_pool = pos_pool.to(device=device, dtype=torch.bool, non_blocking=True)
        else:
            z_pool = z_anchor.detach()
            uid_pool = uid_anchor
            sid_pool = sid_anchor
            pos_pool = pos_anchor

        # Remap uid within pool to avoid sparse uid -> huge allocation.
        uniq_uid, uid_pool_remap = torch.unique(uid_pool, sorted=True, return_inverse=True)
        num_prompts = int(uniq_uid.numel())
        if num_prompts <= 0:
            return None, {}

        # Prompt prototypes from DETACHED pool embeddings.
        # IMPORTANT: we only use POSITIVE candidates to build prototypes, so the
        # cross-buffering (lambda_n) is driven by correct trajectories instead of
        # noisy/non-positive responses.
        z_pool_norm = F.normalize(z_pool, p=2, dim=-1)
        g = torch.zeros(num_prompts, z_pool_norm.size(-1), device=device, dtype=z_pool_norm.dtype)
        cnt = torch.zeros(num_prompts, device=device, dtype=z_pool_norm.dtype)
        pos_mask = pos_pool.to(dtype=torch.bool)
        if bool(pos_mask.any()):
            uid_pos = uid_pool_remap[pos_mask]
            z_pos = z_pool_norm[pos_mask]
            g.index_add_(0, uid_pos, z_pos)
            cnt.index_add_(0, uid_pos, torch.ones_like(uid_pos, dtype=z_pool_norm.dtype))

        has_pos = cnt > 0  # [num_prompts]
        g = F.normalize(g / cnt.clamp(min=1.0).unsqueeze(-1), p=2, dim=-1)
        sim_pp = torch.matmul(g, g.transpose(0, 1))
        lambda_pp = (1.0 - (sim_pp + 1.0) * 0.5).detach()
        # If either prompt has no positive candidates, we disable buffering and
        # enforce strong cross separation for that pair.
        missing = (~has_pos).unsqueeze(1) | (~has_pos).unsqueeze(0)  # [num_prompts, num_prompts]
        lambda_pp = torch.where(missing, torch.ones_like(lambda_pp), lambda_pp)

        tau = self.mdc_mcpo_cl_temperature
        gamma = self.mdc_mcpo_cl_gamma

        logits = torch.matmul(z_anchor, z_pool.transpose(0, 1)) / tau  # (B, N)
        logits = logits.clamp(min=-50.0, max=50.0)
        exp_logits = torch.exp(logits)

        B = z_anchor.size(0)
        N = z_pool.size(0)
        # Vectorized masks (anchor i as row, candidate j as column)
        uid_i = uid_anchor.view(B, 1)
        uid_j = uid_pool.view(1, N)
        sid_i = sid_anchor.view(B, 1)
        sid_j = sid_pool.view(1, N)
        pos_j = pos_pool.view(1, N)
        pos_i = pos_anchor.view(B)

        uid_eq = uid_i == uid_j
        uid_neq = ~uid_eq
        sid_eq = sid_i == sid_j
        sid_neq = ~sid_eq
        not_self = torch.ones((B, N), device=device, dtype=torch.bool)
        # Exclude self for numerators.
        if pool_self_idx is not None:
            pool_self_idx = pool_self_idx.to(device=device, dtype=torch.long).reshape(-1)
            if pool_self_idx.numel() == B:
                not_self[torch.arange(B, device=device), pool_self_idx.clamp(min=0, max=N - 1)] = False
        elif N >= B:
            idx = torch.arange(B, device=device)
            not_self[idx, idx] = False

        # Paper-aligned: C_intra excludes the anchor itself.
        mask_Z_intra = uid_eq & pos_j & not_self
        mask_Z_inter = sid_eq & uid_neq & pos_j

        # λ_n per anchor-candidate: λ_n(uid_i, uid_j) with no grad (use remapped uids)
        # NOTE: uid_pool_remap is length-N. For anchors, we must map uid_anchor -> [0, num_prompts).
        uid_anchor_remap = torch.searchsorted(uniq_uid, uid_anchor).to(dtype=torch.long)  # [B]
        lam_mat = lambda_pp.index_select(0, uid_anchor_remap).index_select(1, uid_pool_remap)  # [B, N]
        # Soft cross attraction weight w in [0, 1] from prompt similarity prototypes.
        w_mat = (1.0 - lam_mat).to(dtype=logits.dtype).detach()

        # Cross-domain denominator includes all cross candidates (pos + neg) to
        # provide real separation gradients via logZ.
        mask_Z_cross_den = sid_neq
        # Cross-domain attraction is applied only to cross *positive* candidates.
        mask_num_cross_pos = sid_neq & pos_j
        # Cross-domain separation focuses on cross negatives.
        mask_cross_neg = sid_neq & (~pos_j)

        Z_intra = (exp_logits * mask_Z_intra.to(dtype=exp_logits.dtype)).sum(dim=1)
        Z_inter = (exp_logits * mask_Z_inter.to(dtype=exp_logits.dtype)).sum(dim=1)
        Z_cross = (exp_logits * lam_mat.to(dtype=exp_logits.dtype) * mask_Z_cross_den.to(dtype=exp_logits.dtype)).sum(dim=1)
        Z = Z_intra + Z_inter + Z_cross + 1e-8
        logZ = torch.log(Z)

        # Numerators for intra/inter losses exclude the anchor itself
        mask_num_intra = uid_eq & pos_j & not_self
        mask_num_inter = sid_eq & uid_neq & pos_j
        cnt_intra = mask_num_intra.sum(dim=1).to(dtype=logits.dtype)
        cnt_inter = mask_num_inter.sum(dim=1).to(dtype=logits.dtype)

        sum_intra = (logits * mask_num_intra.to(dtype=logits.dtype)).sum(dim=1)
        sum_inter = (logits * mask_num_inter.to(dtype=logits.dtype)).sum(dim=1)

        mean_intra = torch.where(cnt_intra > 0, sum_intra / cnt_intra.clamp(min=1.0), sum_intra.new_zeros((B,)))
        mean_inter = torch.where(cnt_inter > 0, sum_inter / cnt_inter.clamp(min=1.0), sum_inter.new_zeros((B,)))

        # L_intra_i = -mean(logits_ij) + logZ_i   (only when cnt_intra_i > 0)
        L_intra = torch.where(cnt_intra > 0, -mean_intra + logZ, logZ.new_zeros((B,)))
        L_inter = torch.where(cnt_inter > 0, -mean_inter + logZ, logZ.new_zeros((B,)))

        # Cross attraction (soft): weighted by w_mat, only cross-positive candidates contribute.
        weight_cross_pos = (w_mat * mask_num_cross_pos.to(dtype=w_mat.dtype)).to(dtype=logits.dtype)
        cnt_cross_pos_w = weight_cross_pos.sum(dim=1).to(dtype=logits.dtype)
        sum_cross_pos = (logits * weight_cross_pos).sum(dim=1)
        mean_cross_pos = torch.where(
            cnt_cross_pos_w > 0,
            sum_cross_pos / cnt_cross_pos_w.clamp(min=1.0),
            sum_cross_pos.new_zeros((B,)),
        )
        L_cross_attr = torch.where(cnt_cross_pos_w > 0, -mean_cross_pos + logZ, logZ.new_zeros((B,)))

        # Cross separation: explicit penalty on cross-negative candidates.
        cnt_cross_neg = mask_cross_neg.sum(dim=1).to(dtype=logits.dtype)
        Z_cross_neg = (
            exp_logits * lam_mat.to(dtype=exp_logits.dtype) * mask_cross_neg.to(dtype=exp_logits.dtype)
        ).sum(dim=1)
        logZ_cross_neg = torch.log(Z_cross_neg + 1e-8)
        L_cross_sep = torch.where(cnt_cross_neg > 0, logZ_cross_neg, logZ.new_zeros((B,)))

        sum_cross_neg = (logits * mask_cross_neg.to(dtype=logits.dtype)).sum(dim=1)
        mean_cross_neg_logits = torch.where(
            cnt_cross_neg > 0,
            sum_cross_neg / cnt_cross_neg.clamp(min=1.0),
            sum_cross_neg.new_zeros((B,)),
        )
        margin_cross_logits = mean_cross_pos - mean_cross_neg_logits

        per_anchor = (
            L_intra
            + gamma * L_inter
            + self.mdc_mcpo_cross_attr_coef * L_cross_attr
            + self.mdc_mcpo_cross_sep_coef * L_cross_sep
        )
        pos_count = float(pos_i.to(dtype=torch.float32).sum().item())
        pos_ratio = float(pos_i.to(dtype=torch.float32).mean().item())
        sim = torch.matmul(z_anchor.detach(), z_pool.transpose(0, 1)).to(torch.float32)
        sim_intra_mask = mask_num_intra
        sim_inter_mask = mask_num_inter
        sim_cross_mask = mask_Z_cross_den
        sim_cross_pos_mask = mask_num_cross_pos
        sim_cross_neg_mask = mask_cross_neg
        sim_intra = (
            float(sim.masked_select(sim_intra_mask).mean().item())
            if bool(sim_intra_mask.any())
            else 0.0
        )
        sim_inter = (
            float(sim.masked_select(sim_inter_mask).mean().item())
            if bool(sim_inter_mask.any())
            else 0.0
        )
        sim_cross = (
            float(sim.masked_select(sim_cross_mask).mean().item())
            if bool(sim_cross_mask.any())
            else 0.0
        )
        sim_cross_pos = (
            float(sim.masked_select(sim_cross_pos_mask).mean().item())
            if bool(sim_cross_pos_mask.any())
            else 0.0
        )
        sim_cross_neg = (
            float(sim.masked_select(sim_cross_neg_mask).mean().item())
            if bool(sim_cross_neg_mask.any())
            else 0.0
        )
        pool_rollout_repr_f = 1.0 if self.mdc_mcpo_cl_pool_use_rollout_repr else 0.0
        if not bool(pos_i.any()):
            return None, {
                "actor/mdc_mcpo_cl_loss": 0.0,
                "actor/mdc_mcpo_cl_anchors": 0.0,
                "actor/mdc_mcpo_pos_count": pos_count,
                "actor/mdc_mcpo_pos_ratio": pos_ratio,
                "actor/mdc_mcpo_sim_intra_mean": sim_intra,
                "actor/mdc_mcpo_sim_inter_mean": sim_inter,
                "actor/mdc_mcpo_sim_cross_mean": sim_cross,
                "actor/mdc_mcpo_sim_cross_pos_mean": sim_cross_pos,
                "actor/mdc_mcpo_sim_cross_neg_mean": sim_cross_neg,
                "actor/mdc_mcpo_cl_repr_reuse": 1.0 if precomputed_last_token_repr is not None else 0.0,
                "actor/mdc_mcpo_cl_time_ms": (time.perf_counter() - t0) * 1000.0,
                "actor/mdc_mcpo_cross_attr_coef": self.mdc_mcpo_cross_attr_coef,
                "actor/mdc_mcpo_cross_sep_coef": self.mdc_mcpo_cross_sep_coef,
                "actor/mdc_mcpo_cross_attr_loss": 0.0,
                "actor/mdc_mcpo_cross_sep_loss": 0.0,
                "actor/mdc_mcpo_cross_pos_weight_mean": 0.0,
                "actor/mdc_mcpo_L_intra_mean": 0.0,
                "actor/mdc_mcpo_L_inter_mean": 0.0,
                "actor/mdc_mcpo_pool_rollout_repr": pool_rollout_repr_f,
                "actor/mdc_mcpo_logit_same_prompt_pos_mean": 0.0,
                "actor/mdc_mcpo_logit_same_domain_diff_prompt_mean": 0.0,
                "actor/mdc_mcpo_logit_cross_pos_mean": 0.0,
                "actor/mdc_mcpo_logit_cross_neg_mean": 0.0,
                "actor/mdc_mcpo_logit_cross_margin_mean": 0.0,
                "actor/mdc_mcpo_cnt_intra_pos_per_anchor": 0.0,
                "actor/mdc_mcpo_cnt_inter_pos_per_anchor": 0.0,
                "actor/mdc_mcpo_cnt_cross_pos_per_anchor": 0.0,
                "actor/mdc_mcpo_cnt_cross_neg_per_anchor": 0.0,
            }

        cl_loss = per_anchor[pos_i].mean()
        # Component losses for debugging (averaged over positive anchors only).
        cross_attr_loss = float(L_cross_attr[pos_i].mean().item())
        cross_sep_loss = float(L_cross_sep[pos_i].mean().item())
        intra_loss_m = float(L_intra[pos_i].mean().item())
        inter_loss_m = float(L_inter[pos_i].mean().item())

        # Average w among cross-positive candidates for readability.
        cnt_cross_pos_raw = mask_num_cross_pos.sum(dim=1).to(dtype=logits.dtype)  # [B]
        sum_w_cross_pos = (w_mat * mask_num_cross_pos.to(dtype=w_mat.dtype)).sum(dim=1).to(dtype=logits.dtype)  # [B]
        w_avg_per_anchor = torch.where(
            cnt_cross_pos_raw > 0,
            sum_w_cross_pos / cnt_cross_pos_raw.clamp(min=1.0),
            sum_w_cross_pos.new_zeros((B,)),
        )
        cross_pos_weight_mean = float(w_avg_per_anchor[pos_i].mean().item())

        def _mean_over_positive_anchors(vec: torch.Tensor, *extra: torch.Tensor) -> float:
            m = pos_i
            for e in extra:
                m = m & e
            if not bool(m.any()):
                return 0.0
            return float(vec[m].mean().item())

        logit_same_prompt = _mean_over_positive_anchors(mean_intra, cnt_intra > 0)
        logit_same_domain_dp = _mean_over_positive_anchors(mean_inter, cnt_inter > 0)
        logit_cross_pos_m = _mean_over_positive_anchors(mean_cross_pos, cnt_cross_pos_w > 0)
        logit_cross_neg_m = _mean_over_positive_anchors(mean_cross_neg_logits, cnt_cross_neg > 0)
        logit_cross_margin_m = _mean_over_positive_anchors(
            margin_cross_logits,
            cnt_cross_pos_w > 0,
            cnt_cross_neg > 0,
        )
        cnt_sp_m = float(cnt_intra[pos_i].mean().item())
        cnt_sd_m = float(cnt_inter[pos_i].mean().item())
        cnt_xp_m = float(cnt_cross_pos_raw[pos_i].mean().item())
        cnt_xn_m = float(cnt_cross_neg[pos_i].mean().item())
        metrics = {
            "actor/mdc_mcpo_cl_loss": cl_loss.detach().item(),
            "actor/mdc_mcpo_cl_anchors": pos_count,
            "actor/mdc_mcpo_pos_count": pos_count,
            "actor/mdc_mcpo_pos_ratio": pos_ratio,
            "actor/mdc_mcpo_sim_intra_mean": sim_intra,
            "actor/mdc_mcpo_sim_inter_mean": sim_inter,
            "actor/mdc_mcpo_sim_cross_mean": sim_cross,
            "actor/mdc_mcpo_sim_cross_pos_mean": sim_cross_pos,
            "actor/mdc_mcpo_sim_cross_neg_mean": sim_cross_neg,
            "actor/mdc_mcpo_cl_repr_reuse": 1.0 if precomputed_last_token_repr is not None else 0.0,
            "actor/mdc_mcpo_cl_time_ms": (time.perf_counter() - t0) * 1000.0,
            "actor/mdc_mcpo_cross_attr_coef": self.mdc_mcpo_cross_attr_coef,
            "actor/mdc_mcpo_cross_sep_coef": self.mdc_mcpo_cross_sep_coef,
            "actor/mdc_mcpo_cross_attr_loss": cross_attr_loss,
            "actor/mdc_mcpo_cross_sep_loss": cross_sep_loss,
            "actor/mdc_mcpo_cross_pos_weight_mean": cross_pos_weight_mean,
            "actor/mdc_mcpo_L_intra_mean": intra_loss_m,
            "actor/mdc_mcpo_L_inter_mean": inter_loss_m,
            "actor/mdc_mcpo_pool_rollout_repr": pool_rollout_repr_f,
            "actor/mdc_mcpo_logit_same_prompt_pos_mean": logit_same_prompt,
            "actor/mdc_mcpo_logit_same_domain_diff_prompt_mean": logit_same_domain_dp,
            "actor/mdc_mcpo_logit_cross_pos_mean": logit_cross_pos_m,
            "actor/mdc_mcpo_logit_cross_neg_mean": logit_cross_neg_m,
            "actor/mdc_mcpo_logit_cross_margin_mean": logit_cross_margin_m,
            "actor/mdc_mcpo_cnt_intra_pos_per_anchor": cnt_sp_m,
            "actor/mdc_mcpo_cnt_inter_pos_per_anchor": cnt_sd_m,
            "actor/mdc_mcpo_cnt_cross_pos_per_anchor": cnt_xp_m,
            "actor/mdc_mcpo_cnt_cross_neg_per_anchor": cnt_xn_m,
        }
        return cl_loss, metrics

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def update_policy(self, data: DataProto):
        # make sure we are in training mode
        self.actor_module.train()
        if self.gradient_mcpo_enable:
            first_update = self._gradient_mcpo_update_step == 0
            self._gradient_mcpo_update_step = int(data.meta_info.get("global_steps", self._gradient_mcpo_update_step + 1))
            if first_update:
                self._gradient_mcpo_first_update_step = self._gradient_mcpo_update_step

        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error

        select_keys = [
            "responses",
            "response_mask",
            "input_ids",
            "attention_mask",
            "position_ids",
            "old_log_probs",
            "advantages",
        ]
        if self.config.use_kl_loss:
            select_keys.append("ref_log_prob")
        # Include pre-computed IS weights if present in batch
        # Weights are computed centrally in trainer and added to batch when algorithm.rollout_is=True
        if "rollout_is_weights" in data.batch.keys():
            select_keys.append("rollout_is_weights")
        # Include rollout_log_probs for computing rollout_corr metrics in bypass mode
        if "rollout_log_probs" in data.batch.keys():
            select_keys.append("rollout_log_probs")
        if self.gradient_mcpo_enable and "mcpo_old_policy_entropy" in data.batch.keys():
            select_keys.append("mcpo_old_policy_entropy")
        if "mcpo_is_support" in data.batch.keys():
            select_keys.append("mcpo_is_support")
        need_source_id = (
            self.meta_enable
            or self.outer_enable
            or self.mcpo_enable
            or self.flow_mcpo_enable
            or self.mdc_mcpo_cl_enable
            or self.gradient_mcpo_enable
        )
        if "source_id" in data.batch.keys():
            select_keys.append("source_id")
        if self.mdc_mcpo_cl_enable and "token_level_rewards" in data.batch.keys():
            select_keys.append("token_level_rewards")
        # Optional rollout-side cached last-token representations for MDC pool construction.
        if self.mdc_mcpo_cl_enable and "mdc_last_token_repr" in data.batch.keys():
            select_keys.append("mdc_last_token_repr")
        loss_mode = self.config.policy_loss.get("loss_mode", "vanilla")
        if loss_mode in {"real", "dp_mcpo_pc"}:
            if "token_level_scores" in data.batch.keys():
                select_keys.append("token_level_scores")
            if "seq_level_rewards" in data.batch.keys():
                select_keys.append("seq_level_rewards")
            if "uid_int" in data.batch.keys():
                select_keys.append("uid_int")
        if loss_mode == "dp_mcpo_pc":
            if "token_level_rewards" in data.batch.keys():
                select_keys.append("token_level_rewards")
            if "dp_mcpo_dp_fit_scores" in data.batch.keys():
                select_keys.append("dp_mcpo_dp_fit_scores")
            if "dp_mcpo_pc_scores" in data.batch.keys():
                select_keys.append("dp_mcpo_pc_scores")
            if "dp_mcpo_sd_scores" in data.batch.keys():
                select_keys.append("dp_mcpo_sd_scores")
        if self.flow_mcpo_enable:
            for key in (
                "flow_mcpo_prompt_repr",
                "flow_mcpo_meta_target",
                "flow_mcpo_log_z",
                "flow_mcpo_scale",
            ):
                if key in data.batch.keys():
                    select_keys.append(key)
        if self.causal_mcpo_aux_enable and "causal_mcpo_confidence" in data.batch.keys():
            select_keys.append("causal_mcpo_confidence")

        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()
        non_tensor_select_keys = ["multi_modal_inputs"] if has_multi_modal_inputs else []
        if need_source_id and "source_id" not in data.batch.keys() and "data_source" in data.non_tensor_batch.keys():
            non_tensor_select_keys.append("data_source")
        # For MGS grouping by data_source, force keeping raw data_source in non-tensor batch
        # even when source_id already exists in tensor batch.
        if (
            self.mgs_enable
            and self.mgs_task_key == "data_source"
            and "data_source" in data.non_tensor_batch.keys()
            and "data_source" not in non_tensor_select_keys
        ):
            non_tensor_select_keys.append("data_source")
        if loss_mode in {"real", "dp_mcpo_pc"} and "uid" in data.non_tensor_batch.keys():
            non_tensor_select_keys.append("uid")
        if (
            (self.mdc_mcpo_cl_enable or self.gradient_mcpo_enable)
            and "uid" in data.non_tensor_batch.keys()
            and "uid" not in non_tensor_select_keys
        ):
            non_tensor_select_keys.append("uid")
        if self.atomic_mcpo_enable:
            for key in (
                "mcpo_event_anchor_positions",
                "mcpo_event_polarities",
                "mcpo_event_teacher_ids",
                "mcpo_event_teacher_logprobs",
                "mcpo_event_weights",
                "mcpo_event_is_core",
                "mcpo_event_is_cross",
            ):
                if key in data.non_tensor_batch.keys():
                    non_tensor_select_keys.append(key)

        data = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)

        prefill_limit = 0
        if self.gradient_mcpo_enable and self.gradient_mcpo_prefill_responses:
            prefill_limit = max(0, min(
                self.gradient_mcpo_prefill_responses,
                int(data.meta_info.get("mcpo_prefill_responses", self.gradient_mcpo_prefill_responses)),
            ))
            first_uid = self._gradient_mcpo_update_step * len(data)
            data.batch["mcpo_rollout_uid"] = torch.arange(
                first_uid, first_uid + len(data), device=data.batch["responses"].device
            )

        # Split to make minibatch iterator for updating the actor
        # See PPO paper for details. https://arxiv.org/abs/1707.06347
        if self.mcpo_enable and "mcpo_is_support" in data.batch.keys():
            mini_batches = [data]
        else:
            mini_batches = data.split(self.config.ppo_mini_batch_size)

        on_policy = len(mini_batches) == 1 and self.config.ppo_epochs == 1

        if self.mcpo_enable:
            return self._update_policy_mcpo(
                mini_batches=mini_batches,
                temperature=temperature,
                on_policy=on_policy,
            )

        def _resolve_mgs_task_name(
            micro_batch: DataProto,
            source_id: torch.Tensor | None,
        ) -> str:
            # Keep legacy MGS behavior from 011-MGS: one task label per micro-batch.
            # The only intended divergence is task source: read data_source first.
            raw = micro_batch.non_tensor_batch.get("data_source", None)
            if raw is None:
                raw = micro_batch.non_tensor_batch.get("ability", None)
            if raw is None and isinstance(source_id, torch.Tensor) and source_id.numel() > 0:
                return f"source_{int(source_id.reshape(-1)[0].item())}"
            if isinstance(raw, np.ndarray):
                return str(raw.reshape(-1)[0]) if raw.size > 0 else "default"
            if isinstance(raw, (list, tuple)):
                return str(raw[0]) if len(raw) > 0 else "default"
            if raw is None:
                return "default"
            return str(raw)

        def _accumulate_grads_to_mgs_buffer(
            buffer_dict: dict[str, list[torch.Tensor]],
            task_name: str,
            current_params: list[torch.nn.Parameter],
        ) -> None:
            if task_name not in buffer_dict:
                buffer_dict[task_name] = []
                for p in current_params:
                    if p.grad is not None:
                        buffer_dict[task_name].append(p.grad.detach().clone())
                    else:
                        buffer_dict[task_name].append(torch.zeros_like(p))
            else:
                for buf, p in zip(buffer_dict[task_name], current_params):
                    if p.grad is not None:
                        buf.add_(p.grad)

        metrics = {"actor/pg_loss": 0.0, "actor/kl_loss": 0.0}
        if self.gradient_mcpo_enable and self.gradient_mcpo_prefill_responses:
            metrics["actor/mcpo_prefill_limit"] = [float(prefill_limit)]
        if self.outer_enable:
            metrics["actor/pg_loss_raw"] = 0.0
            if self.outer_mode == "meta_gradient":
                metrics["actor/outer_meta_loss"] = 0.0
        for _ in range(self.config.ppo_epochs):
            for batch_idx, mini_batch in enumerate(mini_batches):
                should_prefill = prefill_limit > 0 and (
                    self.gradient_mcpo_max_policy_age == 0
                    or (self._gradient_mcpo_update_step == 0 and batch_idx == 0)
                )
                if should_prefill:
                    append_to_dict(metrics, self._prefill_gradient_mcpo_bank(
                        mini_batch, temperature, on_policy, prefill_limit,
                    ))
                in_warmup = (
                    self.mdc_mcpo_cl_enable
                    and self.mdc_mcpo_cl_warmup_batches > 0
                    and self._mdc_cl_warmup_optimizer_steps_done < self.mdc_mcpo_cl_warmup_batches
                )
                if self.config.use_dynamic_bsz:
                    max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    micro_batches, _ = prepare_dynamic_batch(mini_batch, max_token_len=max_token_len)
                else:
                    self.gradient_accumulation = (
                        self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    )
                    micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)

                if need_source_id:
                    for source_micro_batch in micro_batches:
                        if "source_id" in source_micro_batch.batch.keys():
                            source_micro_batch.batch["source_id"] = source_micro_batch.batch["source_id"].to(dtype=torch.long)
                        elif "data_source" in source_micro_batch.non_tensor_batch:
                            source_micro_batch.batch["source_id"] = self._encode_data_sources(
                                source_micro_batch.non_tensor_batch["data_source"],
                                device=torch.device("cpu"),
                            )

                # Keep 011-MGS semantics: do not split micro-batches by label here.
                # Task identity is resolved once per micro-batch during accumulation.

                # MDC-MCPO: build a detached mini-batch contrastive pool (z/uid/sid/pos) to avoid
                # micro-batch-only negatives while keeping memory bounded (grad flows only through anchors).
                mdc_mini_pool: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
                mdc_micro_pool_index: list[torch.Tensor] | None = None
                if (
                    self.mdc_mcpo_cl_enable
                    and self.mdc_mcpo_cl_scope == "mini_batch"
                    and not self.crc_cl_end_minibatch
                    and len(micro_batches) > 0
                    and "token_level_rewards" in mini_batch.batch.keys()
                ):
                    root = self._get_root_actor_module()
                    projector = getattr(root, "mdc_mcpo_projector", None)
                    if projector is not None:
                        z_list: list[torch.Tensor] = []
                        uid_list: list[torch.Tensor] = []
                        sid_list: list[torch.Tensor] = []
                        pos_list: list[torch.Tensor] = []
                        self_idx_list: list[torch.Tensor] = []
                        pool_offset = 0
                        with torch.no_grad():
                            for mb in micro_batches:
                                mb = mb.to(get_device_id())
                                mi = {**mb.batch, **mb.non_tensor_batch}
                                if "source_id" not in mi and "data_source" in mi:
                                    mi["source_id"] = self._encode_data_sources(mi["data_source"], device=mi["response_mask"].device)
                                # Pool must use the same policy state as anchor forwards. Rollout-cached
                                # mdc_last_token_repr is from data collection and is stale under PPO multi-epoch
                                # updates; using it makes CL optimize inconsistent targets (sim collapses while
                                # cl_loss stays flat). Optional fast path keeps old behavior.
                                last_repr = None
                                if self.mdc_mcpo_cl_pool_use_rollout_repr:
                                    last_repr = mi.get("mdc_last_token_repr", None)
                                    if isinstance(last_repr, torch.Tensor):
                                        last_repr = last_repr.to(device=get_device_id(), non_blocking=True)
                                if last_repr is None:
                                    last_repr = self._forward_micro_batch_mdc_last_repr_only(
                                        mi,
                                        temperature=temperature,
                                    )
                                    if last_repr is None:
                                        continue
                                proj_params = list(projector.parameters())
                                proj_dtype = proj_params[0].dtype if proj_params else last_repr.dtype
                                z_det = F.normalize(projector(last_repr.to(dtype=proj_dtype)), p=2, dim=-1).to(torch.float32)
                                uid_det = as_torch_index(mi.get("uid"), device=z_det.device).reshape(-1).to(torch.long)
                                sid_det = mi["source_id"].to(device=z_det.device, dtype=torch.long).reshape(-1)
                                scores = mi["token_level_rewards"].sum(dim=-1).to(device=z_det.device, dtype=torch.float32)
                                pos_det = scores > self.mdc_mcpo_positive_reward_threshold
                                bsz = int(z_det.size(0))
                                if uid_det.numel() != bsz or sid_det.numel() != bsz:
                                    continue
                                z_list.append(z_det)
                                uid_list.append(uid_det)
                                sid_list.append(sid_det)
                                pos_list.append(pos_det)
                                self_idx_list.append(torch.arange(pool_offset, pool_offset + bsz, device=z_det.device, dtype=torch.long))
                                pool_offset += bsz
                        if z_list:
                            z_pool = torch.cat(z_list, dim=0)
                            uid_pool = torch.cat(uid_list, dim=0)
                            sid_pool = torch.cat(sid_list, dim=0)
                            pos_pool = torch.cat(pos_list, dim=0)
                            mdc_mini_pool = (z_pool, uid_pool, sid_pool, pos_pool)
                            # Store per-micro pool indices for exact self-exclusion during training.
                            mdc_micro_pool_index = list(self_idx_list)

                self.actor_optimizer.zero_grad()
                outer_mini_plan = None
                if self.outer_enable and self.outer_mode == "meta_gradient" and self.outer_meta_scope == "mini_batch":
                    outer_mini_plan = self._build_outer_meta_mini_batch_plan(
                        micro_batches=micro_batches,
                        temperature=temperature,
                        on_policy=on_policy,
                        loss_mode=loss_mode,
                    )
                    if outer_mini_plan is not None:
                        append_to_dict(metrics, outer_mini_plan.get("metrics", {}))
                meta_mini_ctx = None
                if self.meta_enable and self.meta_scope == "mini_batch":
                    meta_mini_ctx = self._build_meta_mini_batch_context(
                        micro_batches=micro_batches,
                        temperature=temperature,
                    )

                crc_pg_accum: torch.Tensor | None = None
                crc_h_list: list[torch.Tensor] = []
                crc_uid_tensors: list[torch.Tensor] = []
                crc_sid_tensors: list[torch.Tensor] = []
                crc_rew_tensors: list[torch.Tensor] = []
                crc_resp_mask_list: list[torch.Tensor] = []
                mgs_task_grad_buffer: dict[str, list[torch.Tensor]] = {}

                for micro_batch_idx, micro_batch in enumerate(micro_batches):
                    micro_batch = micro_batch.to(get_device_id())
                    micro_batch_metrics = {}
                    model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
                    if (
                        self.mdc_mcpo_cl_enable
                        and self.mdc_mcpo_cl_scope == "mini_batch"
                        and not self.crc_cl_end_minibatch
                        and mdc_micro_pool_index is not None
                        and micro_batch_idx < len(mdc_micro_pool_index)
                    ):
                        model_inputs["mdc_mcpo_pool_index"] = mdc_micro_pool_index[micro_batch_idx].to(
                            device=get_device_id(), non_blocking=True
                        )
                    response_mask = model_inputs["response_mask"]
                    old_log_prob = model_inputs["old_log_probs"]
                    advantages = model_inputs["advantages"]
                    source_id = model_inputs.get("source_id", None)
                    if need_source_id and source_id is None and "data_source" in model_inputs:
                        source_id = self._encode_data_sources(model_inputs["data_source"], device=response_mask.device)
                        model_inputs["source_id"] = source_id
                    elif isinstance(source_id, torch.Tensor):
                        source_id = source_id.to(device=response_mask.device, dtype=torch.long)
                        model_inputs["source_id"] = source_id

                    entropy_coeff = 0.0 if self.gradient_mcpo_enable else self.config.entropy_coeff
                    loss_agg_mode = self.config.loss_agg_mode

                    # Entropy is load-bearing for MCPO cutpoints and reuses the actor logits.
                    calculate_entropy = (
                        self.config.calculate_entropy or (entropy_coeff != 0) or self.gradient_mcpo_enable
                    )

                    if self.config.use_dynamic_bsz:
                        loss_scale_factor = response_mask.shape[0] / self.config.ppo_mini_batch_size
                    else:
                        loss_scale_factor = 1 / self.gradient_accumulation

                    # all return token-aligned tensors over the response.
                    mdc_last_token_repr = None
                    atomic_mcpo_topk_ids = None
                    atomic_mcpo_topk_logits = None
                    gradient_mcpo_token_sketch = None
                    gradient_mcpo_retained_mass = None
                    probe_interval = self.gradient_mcpo_probe_interval
                    probe_step = self._gradient_mcpo_update_step
                    probe_mcpo_hidden = (
                        self.gradient_mcpo_enable
                        and self.gradient_mcpo_interaction in {"exact_readout", "semantic_gradient"}
                        and self.gradient_mcpo_usage == "contrastive"
                        and probe_interval > 0
                        and (probe_step - self._gradient_mcpo_first_update_step < 2 or probe_step % probe_interval == 0)
                        and self._gradient_mcpo_last_probe_step != probe_step
                    )
                    if self.gradient_mcpo_enable:
                        (
                            entropy,
                            log_prob,
                            gradient_mcpo_token_sketch,
                            gradient_mcpo_retained_mass,
                        ) = self._forward_micro_batch(
                            model_inputs,
                            temperature=temperature,
                            calculate_entropy=calculate_entropy,
                            return_gradient_mcpo_factors=True,
                            capture_gradient_mcpo_probe=probe_mcpo_hidden,
                        )
                    elif self.mdc_mcpo_cl_enable and self.atomic_mcpo_enable:
                        (
                            entropy,
                            log_prob,
                            mdc_last_token_repr,
                            atomic_mcpo_topk_ids,
                            atomic_mcpo_topk_logits,
                        ) = self._forward_micro_batch(
                            model_inputs,
                            temperature=temperature,
                            calculate_entropy=calculate_entropy,
                            return_mdc_last_token_repr=True,
                            return_atomic_mcpo_topk=True,
                        )
                    elif self.mdc_mcpo_cl_enable:
                        entropy, log_prob, mdc_last_token_repr = self._forward_micro_batch(
                            model_inputs,
                            temperature=temperature,
                            calculate_entropy=calculate_entropy,
                            return_mdc_last_token_repr=True,
                        )
                    elif self.atomic_mcpo_enable:
                        entropy, log_prob, atomic_mcpo_topk_ids, atomic_mcpo_topk_logits = self._forward_micro_batch(
                            model_inputs,
                            temperature=temperature,
                            calculate_entropy=calculate_entropy,
                            return_atomic_mcpo_topk=True,
                        )
                    else:
                        entropy, log_prob = self._forward_micro_batch(
                            model_inputs, temperature=temperature, calculate_entropy=calculate_entropy
                        )

                    meta_seq_repr = None
                    if (
                        (self.meta_enable or (self.outer_enable and self.outer_use_meta_stats))
                        and self.meta_repr_type == "log_prob"
                    ):
                        meta_seq_repr = self._compute_sequence_repr_from_log_prob(
                            log_prob=log_prob,
                            response_mask=response_mask,
                        ).detach()

                    # for fully_async_policy recipe
                    if hasattr(self.config, "use_rollout_log_probs") and self.config.use_rollout_log_probs:
                        old_log_prob = model_inputs["old_log_probs"]
                    else:
                        if on_policy:
                            old_log_prob = log_prob.detach()
                        else:
                            old_log_prob = model_inputs["old_log_probs"]

                    loss_mode = self.config.policy_loss.get("loss_mode", "vanilla")
                    # vanilla -> verl.trainer.ppo.core_algos.compute_policy_loss_vanilla

                    # Extract pre-computed rollout correction weights if present
                    # Weights are computed centrally in trainer and added when algorithm.rollout_is=True
                    rollout_is_weights = model_inputs.get("rollout_is_weights", None)

                    # Gradient-MCPO runs before the PG loss: in gate mode it returns a
                    # constant per-token modulation that must scale pg_losses before
                    # aggregation, which is only possible at loss-construction time.
                    gradient_mcpo_loss: torch.Tensor | None = None
                    gradient_mcpo_gate: torch.Tensor | None = None
                    polarity_probe = [] if self._gradient_mcpo_probe_hidden is not None else None
                    if self.gradient_mcpo_enable:
                        gradient_mcpo_loss, gradient_mcpo_metrics, gradient_mcpo_gate = (
                            self._compute_gradient_mcpo_loss(
                                model_inputs=model_inputs,
                                token_sketches=gradient_mcpo_token_sketch,
                                retained_probability_mass=gradient_mcpo_retained_mass,
                                entropy=entropy,
                                current_log_probs=log_prob,
                                old_log_probs=old_log_prob,
                                rollout_weights=rollout_is_weights,
                                polarity_probe=polarity_probe,
                            )
                        )
                        micro_batch_metrics.update(gradient_mcpo_metrics)

                    pg_input_weights = rollout_is_weights
                    if gradient_mcpo_gate is not None:
                        if pg_input_weights is None:
                            pg_input_weights = gradient_mcpo_gate
                        else:
                            base_weights = pg_input_weights
                            if base_weights.ndim == 1:
                                base_weights = base_weights[:, None]
                            pg_input_weights = base_weights * gradient_mcpo_gate

                    # gpg -> verl.trainer.ppo.core_algos.compute_policy_loss_gpg
                    # clip_cov -> verl.trainer.ppo.core_algos.compute_policy_loss_clip_cov
                    policy_loss_fn = get_policy_loss_fn(loss_mode)

                    # Compute policy loss (any function is expected to return 2 values)
                    pg_loss, pg_metrics = policy_loss_fn(
                        old_log_prob=old_log_prob,
                        log_prob=log_prob,
                        advantages=advantages,
                        response_mask=response_mask,
                        loss_agg_mode=loss_agg_mode,
                        config=self.config,
                        rollout_is_weights=pg_input_weights,
                        batch=model_inputs,
                    )
                    micro_batch_metrics.update(pg_metrics)
                    micro_batch_metrics["actor/pg_abs_loss"] = float(pg_loss.detach().abs().item())
                    flow_mcpo_z_loss, flow_mcpo_metrics = self._compute_flow_mcpo_calibration_loss(model_inputs)
                    micro_batch_metrics.update(flow_mcpo_metrics)
                    causal_mcpo_aux_loss, causal_mcpo_aux_metrics = self._compute_causal_mcpo_aux_loss(
                        model_inputs=model_inputs,
                        log_prob=log_prob,
                        response_mask=response_mask,
                    )
                    micro_batch_metrics.update(causal_mcpo_aux_metrics)
                    mdc_mcpo_cl_loss: torch.Tensor | None = None
                    mdc_mcpo_cl_metrics: dict[str, Any] = {}
                    if self.mdc_mcpo_cl_enable and not self.crc_cl_end_minibatch:
                        mdc_mcpo_cl_loss, mdc_mcpo_cl_metrics = self._compute_mdc_mcpo_contrastive_loss(
                            model_inputs=model_inputs,
                            response_mask=response_mask,
                            precomputed_last_token_repr=mdc_last_token_repr,
                            mini_pool=mdc_mini_pool,
                            detach_encoder=in_warmup,
                        )
                    micro_batch_metrics.update(mdc_mcpo_cl_metrics)
                    atomic_mcpo_loss: torch.Tensor | None = None
                    if self.atomic_mcpo_enable:
                        atomic_mcpo_loss, atomic_mcpo_metrics = self._compute_atomic_mcpo_loss(
                            model_inputs=model_inputs,
                            current_topk_ids=atomic_mcpo_topk_ids,
                            current_topk_logits=atomic_mcpo_topk_logits,
                        )
                        micro_batch_metrics.update(atomic_mcpo_metrics)
                    if in_warmup:
                        micro_batch_metrics["actor/mdc_mcpo_cl_warmup_active"] = 1.0
                    else:
                        micro_batch_metrics["actor/mdc_mcpo_cl_warmup_active"] = 0.0

                    # Skip if using bypass_mode loss (metrics already computed in pg_metrics)
                    rollout_log_prob = model_inputs.get("rollout_log_probs", None)
                    if loss_mode != "bypass_mode" and rollout_log_prob is not None:
                        # Compute metrics using CURRENT policy π_θ vs π_rollout
                        # Tracks evolving off-policy gap as π_θ updates during mini-batch training
                        from verl.trainer.ppo.rollout_corr_helper import compute_rollout_corr_metrics_from_logprobs

                        rollout_corr_metrics = compute_rollout_corr_metrics_from_logprobs(
                            log_prob=log_prob,
                            rollout_log_prob=rollout_log_prob,
                            response_mask=response_mask,
                        )
                        micro_batch_metrics.update(rollout_corr_metrics)

                    outer_meta_metrics = None
                    if in_warmup:
                        # Warmup: update actor with GRPO/PG (and entropy below) only; still add CL on the projector
                        # path (encoder detached inside _compute_mdc_mcpo_contrastive_loss when detach_encoder=True).
                        policy_loss = pg_loss
                        micro_batch_metrics["actor/mdc_mcpo_cl_coef"] = self.mdc_mcpo_cl_coef
                        if mdc_mcpo_cl_loss is not None and not self.crc_cl_end_minibatch:
                            policy_loss = policy_loss + self.mdc_mcpo_cl_coef * mdc_mcpo_cl_loss
                    else:
                        policy_loss = pg_loss
                        if flow_mcpo_z_loss is not None:
                            policy_loss = policy_loss + self.flow_mcpo_z_loss_coef * flow_mcpo_z_loss
                            micro_batch_metrics["actor/flow_mcpo_z_loss_coef"] = self.flow_mcpo_z_loss_coef
                        if causal_mcpo_aux_loss is not None:
                            policy_loss = policy_loss + self.causal_mcpo_aux_coef * causal_mcpo_aux_loss
                            micro_batch_metrics["actor/causal_mcpo_aux_coef"] = self.causal_mcpo_aux_coef
                        if mdc_mcpo_cl_loss is not None and not self.crc_cl_end_minibatch:
                            policy_loss = policy_loss + self.mdc_mcpo_cl_coef * mdc_mcpo_cl_loss
                            micro_batch_metrics["actor/mdc_mcpo_cl_coef"] = self.mdc_mcpo_cl_coef
                    if atomic_mcpo_loss is not None:
                        policy_loss = policy_loss + self.atomic_mcpo_coef * atomic_mcpo_loss
                        micro_batch_metrics["actor/mcpo_coef"] = self.atomic_mcpo_coef
                        # Emit on zero-event micro-batches with the same denominator as PG loss.
                        micro_batch_metrics["actor/mcpo_weighted_loss"] = float(
                            self.atomic_mcpo_coef * atomic_mcpo_loss.detach().item()
                        )
                    if gradient_mcpo_loss is not None:
                        policy_loss = policy_loss + self.gradient_mcpo_coef * gradient_mcpo_loss
                        micro_batch_metrics["actor/mcpo_coef"] = self.gradient_mcpo_coef
                        micro_batch_metrics["actor/mcpo_weighted_loss"] = float(
                            self.gradient_mcpo_coef * gradient_mcpo_loss.detach().item()
                        )
                        micro_batch_metrics["actor/mcpo_to_pg_abs_ratio"] = float(
                            abs(self.gradient_mcpo_coef * gradient_mcpo_loss.detach().item())
                            / max(abs(pg_loss.detach().item()), 1e-8)
                        )
                    if self.outer_enable and isinstance(source_id, torch.Tensor) and not in_warmup:
                        if self.outer_mode == "meta_gradient":
                            pg_token_losses = self._compute_token_pg_losses(
                                loss_mode=loss_mode,
                                old_log_prob=old_log_prob,
                                log_prob=log_prob,
                                advantages=advantages,
                                response_mask=response_mask,
                                rollout_is_weights=rollout_is_weights,
                            )
                            if pg_token_losses is not None:
                                sample_weights = None
                                controller_loss = None
                                outer_metrics = {}
                                if outer_mini_plan is not None and micro_batch_idx < len(
                                    outer_mini_plan.get("sample_weight_splits", [])
                                ):
                                    sample_weights = outer_mini_plan["sample_weight_splits"][micro_batch_idx]
                                    sample_weights = sample_weights.to(
                                        device=response_mask.device,
                                        dtype=pg_token_losses.dtype,
                                    )
                                    sample_multipliers = sample_weights.detach() * float(sample_weights.numel())
                                    outer_metrics = {
                                        "actor/outer_weight_mean_local": sample_multipliers.mean().item(),
                                        "actor/outer_weight_min_local": sample_multipliers.min().item(),
                                        "actor/outer_weight_max_local": sample_multipliers.max().item(),
                                        "actor/outer_scope_mini_batch": 1.0,
                                    }
                                else:
                                    seq_pg_losses = self._compute_seq_token_mean_losses(pg_token_losses, response_mask)
                                    sample_weights, controller_loss, outer_metrics = self._compute_meta_gradient_sample_weights(
                                        model_inputs=model_inputs,
                                        source_id=source_id,
                                        response_mask=response_mask,
                                        advantages=advantages,
                                        seq_pg_losses=seq_pg_losses,
                                        seq_repr=meta_seq_repr,
                                    )
                                weighted_pg_losses = pg_token_losses * sample_weights.detach().unsqueeze(-1)
                                pg_loss_agg_mode = (
                                    "seq-mean-token-mean" if loss_mode in {"gspo", "sapo"} else loss_agg_mode
                                )
                                policy_loss = agg_loss(
                                    loss_mat=weighted_pg_losses,
                                    loss_mask=response_mask,
                                    loss_agg_mode=pg_loss_agg_mode,
                                    **self.config.global_batch_info,
                                )
                                micro_batch_metrics["actor/outer_num_weights"] = float(sample_weights.numel())
                                micro_batch_metrics.update(outer_metrics)

                                if (
                                    not in_warmup
                                    and outer_mini_plan is None
                                    and self.outer_optimizer is not None
                                    and controller_loss is not None
                                ):
                                    self.outer_optimizer.zero_grad()
                                    controller_loss.backward()
                                    self.outer_optimizer.step()
                                    micro_batch_metrics["actor/outer_meta_loss_step"] = controller_loss.detach().item()
                            else:
                                micro_batch_metrics["actor/outer_fallback_raw_pg"] = 1.0
                        else:
                            if self.outer_use_meta_stats:
                                # Keep old meta-stat computations as detached features only (no additive meta loss).
                                with torch.no_grad():
                                    _, outer_meta_metrics = self._compute_meta_regularization(
                                        model_inputs=model_inputs,
                                        response_mask=response_mask,
                                        source_id=source_id,
                                        seq_repr=meta_seq_repr,
                                    )
                                micro_batch_metrics.update(outer_meta_metrics)

                            outer_weight, outer_metrics = self._compute_outer_pg_weight(
                                source_id=source_id,
                                advantages=advantages,
                                response_mask=response_mask,
                                meta_metrics=outer_meta_metrics,
                            )
                            policy_loss = pg_loss * outer_weight
                            micro_batch_metrics.update(outer_metrics)

                    if calculate_entropy and entropy is not None:
                        entropy_agg = agg_loss(loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)
                        micro_batch_metrics["actor/entropy"] = entropy_agg.detach().item()
                        if entropy_coeff != 0:
                            policy_loss -= entropy_agg * entropy_coeff

                    if self.config.use_kl_loss and not in_warmup:
                        ref_log_prob = model_inputs["ref_log_prob"]
                        # compute kl loss
                        kld = kl_penalty(
                            logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=self.config.kl_loss_type
                        )
                        kl_loss = agg_loss(loss_mat=kld, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

                        policy_loss = policy_loss + kl_loss * self.config.kl_loss_coef
                        metrics["actor/kl_loss"] += kl_loss.detach().item() * loss_scale_factor
                        micro_batch_metrics["actor/kl_coef"] = self.config.kl_loss_coef

                    if self.config.use_dynamic_bsz:
                        # relative to the dynamic bsz
                        loss = policy_loss * loss_scale_factor
                    else:
                        loss = policy_loss * loss_scale_factor

                    if self.mdc_mcpo_cl_enable and self.crc_cl_end_minibatch:
                        if mdc_last_token_repr is None:
                            raise RuntimeError(
                                "CRC end-of-minibatch CL requires return_mdc_last_token_repr from actor forward."
                            )
                        dev_h = mdc_last_token_repr.device
                        crc_h_list.append(mdc_last_token_repr)
                        crc_uid_tensors.append(
                            as_torch_index(model_inputs.get("uid"), device=dev_h).reshape(-1).to(dtype=torch.long)
                        )
                        crc_sid_tensors.append(
                            model_inputs["source_id"].to(device=dev_h, dtype=torch.long).reshape(-1)
                        )
                        crc_rew_tensors.append(model_inputs["token_level_rewards"].to(device=dev_h))
                        crc_resp_mask_list.append(response_mask.to(device=dev_h))
                        crc_pg_accum = loss if crc_pg_accum is None else crc_pg_accum + loss

                    if self.outer_enable:
                        metrics["actor/pg_loss_raw"] += pg_loss.detach().item() * loss_scale_factor
                        if self.outer_mode == "meta_gradient":
                            metrics["actor/outer_meta_loss"] += (
                                float(micro_batch_metrics.get("actor/outer_meta_loss_step", 0.0)) * loss_scale_factor
                            )
                    metrics["actor/pg_loss"] += policy_loss.detach().item() * loss_scale_factor
                    append_to_dict(metrics, micro_batch_metrics)

                    if not (self.mdc_mcpo_cl_enable and self.crc_cl_end_minibatch):
                        probe_hidden = self._gradient_mcpo_probe_hidden
                        self._gradient_mcpo_probe_hidden = None
                        if (
                            probe_hidden is not None
                            and gradient_mcpo_loss is not None
                            and (
                                micro_batch_metrics["actor/mcpo_cross_active_anchors"]
                                + micro_batch_metrics["actor/mcpo_in_active_anchors"]
                            ) > 0
                        ):
                            auxiliary_weight = self.gradient_mcpo_coef * loss_scale_factor
                            if polarity_probe:
                                polarity_grads = []
                                for term in polarity_probe:
                                    term = term * auxiliary_weight
                                    if self.scaler is not None:
                                        term = self.scaler.scale(term)
                                    (grad,) = torch.autograd.grad(
                                        term, probe_hidden, retain_graph=True, allow_unused=True,
                                    )
                                    polarity_grads.append(grad)
                                if all(grad is not None for grad in polarity_grads):
                                    append_to_dict(metrics, polarity_gradient_metrics(*polarity_grads))
                                del polarity_grads, grad, term
                                polarity_probe.clear()

                            auxiliary = gradient_mcpo_loss * auxiliary_weight
                            if self.scaler is not None:
                                auxiliary = self.scaler.scale(auxiliary)
                            (aux_hidden_grad,) = torch.autograd.grad(
                                auxiliary, probe_hidden, retain_graph=True, allow_unused=True,
                            )
                            if aux_hidden_grad is not None:
                                aux_hidden_grad = aux_hidden_grad.detach().float()

                                def measure_hidden_gradient(total, auxiliary=aux_hidden_grad):
                                    base = total.detach().float() - auxiliary
                                    base_norm = base.norm()
                                    auxiliary_norm = auxiliary.norm()
                                    append_to_dict(metrics, {
                                        "actor/mcpo_hidden_aux_norm": auxiliary_norm.item(),
                                        "actor/mcpo_hidden_base_norm": base_norm.item(),
                                        "actor/mcpo_hidden_aux_to_base": (
                                            auxiliary_norm / base_norm.clamp_min(1e-12)
                                        ).item(),
                                        "actor/mcpo_hidden_aux_base_cosine": (
                                            torch.dot(auxiliary.flatten(), base.flatten())
                                            / (auxiliary_norm * base_norm).clamp_min(1e-24)
                                        ).item(),
                                    })

                                probe_hidden.register_hook(measure_hidden_gradient)
                                self._gradient_mcpo_last_probe_step = probe_step
                        # Keep the diagnostic tensor lifetime bounded to this backward pass.
                        if self.scaler is not None:
                            self.scaler.scale(loss).backward()
                        else:
                            loss.backward()
                        if self.mgs_enable and self.mgs_pcgrad_util is not None:
                            mgs_task_name = _resolve_mgs_task_name(
                                micro_batch=micro_batch,
                                source_id=source_id,
                            )
                            _accumulate_grads_to_mgs_buffer(
                                mgs_task_grad_buffer,
                                mgs_task_name,
                                self.mgs_pcgrad_util.params,
                            )
                            self.actor_optimizer.zero_grad(set_to_none=True)

                if self.mdc_mcpo_cl_enable and self.crc_cl_end_minibatch and crc_pg_accum is not None:
                    append_to_dict(metrics, {"actor/crc_end_minibatch_cl": 1.0})
                    h_all = torch.cat(crc_h_list, dim=0)
                    resp_m_all = torch.cat(crc_resp_mask_list, dim=0)
                    uid_all = torch.cat(crc_uid_tensors, dim=0)
                    sid_all = torch.cat(crc_sid_tensors, dim=0)
                    rew_all = torch.cat(crc_rew_tensors, dim=0)
                    full_mi: dict[str, Any] = {
                        "uid": uid_all,
                        "source_id": sid_all,
                        "token_level_rewards": rew_all,
                    }
                    crc_cl_loss, crc_cl_metrics = self._compute_mdc_mcpo_contrastive_loss(
                        model_inputs=full_mi,
                        response_mask=resp_m_all,
                        precomputed_last_token_repr=h_all,
                        mini_pool=None,
                        detach_encoder=in_warmup,
                    )
                    append_to_dict(metrics, crc_cl_metrics)
                    total_crc = crc_pg_accum
                    if crc_cl_loss is not None:
                        total_crc = total_crc + self.mdc_mcpo_cl_coef * crc_cl_loss
                    append_to_dict(metrics, {"actor/mdc_mcpo_cl_coef": self.mdc_mcpo_cl_coef})
                    if self.scaler is not None:
                        self.scaler.scale(total_crc).backward()
                    else:
                        total_crc.backward()

                if self.mgs_enable and self.mgs_pcgrad_util is not None and not (
                    self.mdc_mcpo_cl_enable and self.crc_cl_end_minibatch
                ):
                    grad_norm, mgs_metrics = self._apply_mgs_pcgrad_and_step(mgs_task_grad_buffer)
                    append_to_dict(metrics, mgs_metrics)
                    append_to_dict(metrics, {"actor/mgs_task_count": float(len(mgs_task_grad_buffer))})
                else:
                    grad_norm = self._optimizer_step()
                if (
                    not in_warmup
                    and self.outer_enable
                    and self.outer_mode == "meta_gradient"
                    and outer_mini_plan is not None
                    and self.outer_optimizer is not None
                    and outer_mini_plan.get("controller_loss", None) is not None
                ):
                    self.outer_optimizer.zero_grad()
                    outer_mini_plan["controller_loss"].backward()
                    self.outer_optimizer.step()
                    metrics["actor/outer_meta_loss"] += float(outer_mini_plan["controller_loss"].detach().item())
                if self.mdc_mcpo_cl_enable and self.mdc_mcpo_cl_warmup_batches > 0:
                    if self._mdc_cl_warmup_optimizer_steps_done < self.mdc_mcpo_cl_warmup_batches:
                        self._mdc_cl_warmup_optimizer_steps_done += 1
                mini_batch_metrics = {
                    "actor/grad_norm": grad_norm.detach().item(),
                    "actor/mdc_mcpo_cl_warmup_done": float(self._mdc_cl_warmup_optimizer_steps_done),
                }
                append_to_dict(metrics, mini_batch_metrics)
        self.actor_optimizer.zero_grad()
        return metrics
