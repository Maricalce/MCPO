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
PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""

import csv
import json
import os
import re
import uuid
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from pprint import pprint
from typing import Any, Optional

import numpy as np
import ray
import torch
from omegaconf import OmegaConf, open_dict
from torch.utils.data import Dataset, Sampler
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm

from verl import DataProto
from verl.experimental.dataset.sampler import AbstractCurriculumSampler
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.config import AlgoConfig
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.causal_mcpo import compute_causal_mcpo_scores
from verl.trainer.ppo.mcpo import MCPOAtomicTeacherBank
from verl.trainer.ppo.core_algos import AdvantageEstimator, agg_loss
from verl.trainer.ppo.source_dp_bank import SourceDrivenDPKnowledgeBank
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    process_validation_metrics,
)
from verl.trainer.ppo.reward import compute_reward, compute_reward_async
from verl.trainer.ppo.utils import Role, WorkerType, need_critic, need_reference_policy, need_reward_model
from verl.utils import tensordict_utils as tu
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path, should_save_ckpt_esi
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.debug import marked_timer
from verl.utils.import_utils import load_class_from_fqn
from verl.utils.metric import reduce_metrics
from verl.utils.py_functional import rename_dict
from verl.utils.rollout_skip import RolloutSkip
from verl.utils.seqlen_balancing import calculate_workload, get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.torch_functional import masked_mean
from verl.utils.tracking import ValidationGenerationsLogger
from verl.workers.config import FSDPEngineConfig
from verl.workers.utils.padding import left_right_2_no_padding, no_padding_2_padding


@dataclass
class ResourcePoolManager:
    """
    Define a resource pool specification. Resource pool will be initialized first.
    """

    resource_pool_spec: dict[str, list[int]]
    mapping: dict[Role, str]
    resource_pool_dict: dict[str, RayResourcePool] = field(default_factory=dict)

    def create_resource_pool(self):
        """Create Ray resource pools for distributed training.

        Initializes resource pools based on the resource pool specification,
        with each pool managing GPU resources across multiple nodes.
        For FSDP backend, uses max_colocate_count=1 to merge WorkerGroups.
        For Megatron backend, uses max_colocate_count>1 for different models.
        """
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            # max_colocate_count means the number of WorkerGroups (i.e. processes) in each RayResourcePool
            # For FSDP backend, using max_colocate_count=3: actor_critic_ref, rollout, reward model (optional)
            # For Megatron backend, we recommend using max_colocate_count>1
            # that can utilize different WorkerGroup for differnt models
            resource_pool = RayResourcePool(
                process_on_nodes=process_on_nodes, use_gpu=True, max_colocate_count=3, name_prefix=resource_pool_name
            )
            self.resource_pool_dict[resource_pool_name] = resource_pool

        self._check_resource_available()

    def get_resource_pool(self, role: Role) -> RayResourcePool:
        """Get the resource pool of the worker_cls"""
        return self.resource_pool_dict[self.mapping[role]]

    def get_n_gpus(self) -> int:
        """Get the number of gpus in this cluster."""
        return sum([n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes])

    def _check_resource_available(self):
        """Check if the resource pool can be satisfied in this ray cluster."""
        node_available_resources = ray._private.state.available_resources_per_node()
        node_available_gpus = {
            node: node_info.get("GPU", 0) if "GPU" in node_info else node_info.get("NPU", 0)
            for node, node_info in node_available_resources.items()
        }

        # check total required gpus can be satisfied
        total_available_gpus = sum(node_available_gpus.values())
        total_required_gpus = sum(
            [n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes]
        )
        if total_available_gpus < total_required_gpus:
            raise ValueError(
                f"Total available GPUs {total_available_gpus} is less than total desired GPUs {total_required_gpus}"
            )


def apply_kl_penalty(data: DataProto, kl_ctrl: core_algos.AdaptiveKLController, kl_penalty="kl"):
    """Apply KL penalty to the token-level rewards.

    This function computes the KL divergence between the reference policy and current policy,
    then applies a penalty to the token-level rewards based on this divergence.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.
        kl_ctrl (core_algos.AdaptiveKLController): Controller for adaptive KL penalty.
        kl_penalty (str, optional): Type of KL penalty to apply. Defaults to "kl".

    Returns:
        tuple: A tuple containing:
            - The updated data with token-level rewards adjusted by KL penalty
            - A dictionary of metrics related to the KL penalty
    """
    response_mask = data.batch["response_mask"]
    token_level_scores = data.batch["token_level_scores"]
    batch_size = data.batch.batch_size[0]

    # compute kl between ref_policy and current policy
    # When apply_kl_penalty, algorithm.use_kl_in_reward=True, so the reference model has been enabled.
    kld = core_algos.kl_penalty(
        data.batch["old_log_probs"], data.batch["ref_log_prob"], kl_penalty=kl_penalty
    )  # (batch_size, response_length)
    kld = kld * response_mask
    beta = kl_ctrl.value

    token_level_rewards = token_level_scores - beta * kld

    current_kl = masked_mean(kld, mask=response_mask, axis=-1)  # average over sequence
    current_kl = torch.mean(current_kl, dim=0).item()

    # according to https://github.com/huggingface/trl/blob/951ca1841f29114b969b57b26c7d3e80a39f75a0/trl/trainer/ppo_trainer.py#L837
    kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)
    data.batch["token_level_rewards"] = token_level_rewards

    metrics = {"actor/reward_kl_penalty": current_kl, "actor/reward_kl_penalty_coeff": beta}

    return data, metrics


def compute_response_mask(data: DataProto):
    """Compute the attention mask for the response part of the sequence.

    This function extracts the portion of the attention mask that corresponds to the model's response,
    which is used for masking computations that should only apply to response tokens.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.

    Returns:
        torch.Tensor: The attention mask for the response tokens.
    """
    responses = data.batch["responses"]
    response_length = responses.size(1)
    attention_mask = data.batch["attention_mask"]
    return attention_mask[:, -response_length:]


def compute_advantage(
    data: DataProto,
    adv_estimator: AdvantageEstimator,
    gamma: float = 1.0,
    lam: float = 1.0,
    num_repeat: int = 1,
    norm_adv_by_std_in_grpo: bool = True,
    config: Optional[AlgoConfig] = None,
) -> DataProto:
    """Compute advantage estimates for policy optimization.

    This function computes advantage estimates using various estimators like GAE, GRPO, REINFORCE++, etc.
    The advantage estimates are used to guide policy optimization in RL algorithms.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.
        adv_estimator (AdvantageEstimator): The advantage estimator to use (e.g., GAE, GRPO, REINFORCE++).
        gamma (float, optional): Discount factor for future rewards. Defaults to 1.0.
        lam (float, optional): Lambda parameter for GAE. Defaults to 1.0.
        num_repeat (int, optional): Number of times to repeat the computation. Defaults to 1.
        norm_adv_by_std_in_grpo (bool, optional): Whether to normalize advantages by standard deviation in
            GRPO. Defaults to True.
        config (dict, optional): Configuration dictionary for algorithm settings. Defaults to None.

    Returns:
        DataProto: The updated data with computed advantages and returns.
    """
    # Back-compatible with trainers that do not compute response mask in fit
    if "response_mask" not in data.batch.keys():
        data.batch["response_mask"] = compute_response_mask(data)
    adv_estimator_name = str(adv_estimator).strip().lower().split(".")[-1]
    # prepare response group
    if adv_estimator == AdvantageEstimator.GAE:
        # Compute advantages and returns using Generalized Advantage Estimation (GAE)
        advantages, returns = core_algos.compute_gae_advantage_return(
            token_level_rewards=data.batch["token_level_rewards"],
            values=data.batch["values"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
            lam=lam,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
        if config.get("use_pf_ppo", False):
            data = core_algos.compute_pf_ppo_reweight_data(
                data,
                config.pf_ppo.get("reweight_method"),
                config.pf_ppo.get("weight_pow"),
            )
    elif adv_estimator == AdvantageEstimator.GRPO:
        # Initialize the mask for GRPO calculation
        grpo_calculation_mask = data.batch["response_mask"]

        # Call compute_grpo_outcome_advantage with parameters matching its definition
        advantages, returns = core_algos.compute_grpo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=grpo_calculation_mask,
            index=data.non_tensor_batch["uid"],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.DP_MCPO:
        grpo_calculation_mask = data.batch["response_mask"]
        required_keys = ("dp_mcpo_dp_fit_scores", "dp_mcpo_pc_scores", "dp_mcpo_sd_scores")
        missing = [k for k in required_keys if k not in data.batch.keys()]
        if missing:
            raise ValueError(f"DP-MCPO requires meta score tensors in batch. Missing keys: {missing}")

        advantages, returns = core_algos.compute_dp_mcpo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=grpo_calculation_mask,
            index=data.non_tensor_batch["uid"],
            dp_fit_scores=data.batch["dp_mcpo_dp_fit_scores"],
            pc_scores=data.batch["dp_mcpo_pc_scores"],
            sd_scores=data.batch["dp_mcpo_sd_scores"],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
            config=config,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.FLOW_MCPO:
        grpo_calculation_mask = data.batch["response_mask"]
        if "flow_mcpo_scale" not in data.batch.keys():
            raise ValueError("Flow-MCPO requires flow_mcpo_scale in batch before advantage computation.")

        advantages, returns = core_algos.compute_flow_mcpo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=grpo_calculation_mask,
            index=data.non_tensor_batch["uid"],
            flow_mcpo_scale=data.batch["flow_mcpo_scale"],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
            config=config,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.MDC_MCPO or adv_estimator_name == "mdc_mcpo":
        grpo_calculation_mask = data.batch["response_mask"]
        advantages, returns = core_algos.compute_mdc_mcpo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=grpo_calculation_mask,
            index=data.non_tensor_batch["uid"],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
            config=config,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.CRC or adv_estimator_name == "crc":
        grpo_calculation_mask = data.batch["response_mask"]
        advantages, returns = core_algos.compute_crc_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=grpo_calculation_mask,
            index=data.non_tensor_batch["uid"],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
            config=config,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.DMC_GRPO or adv_estimator_name == "dmc_grpo":
        grpo_calculation_mask = data.batch["response_mask"]
        if "dmc_grpo_scale" not in data.batch.keys():
            raise ValueError("DMC-GRPO requires dmc_grpo_scale in batch before advantage computation.")

        advantages, returns = core_algos.compute_dmc_grpo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=grpo_calculation_mask,
            index=data.non_tensor_batch["uid"],
            dmc_grpo_scale=data.batch["dmc_grpo_scale"],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
            config=config,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.CAUSAL_MCPO:
        grpo_calculation_mask = data.batch["response_mask"]
        advantages, returns = core_algos.compute_causal_mcpo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=grpo_calculation_mask,
            index=data.non_tensor_batch["uid"],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
            config=config,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator_name == "gdpo":
        # GDPO: Group reward-Decoupled Normalization Policy Optimization
        grpo_calculation_mask = data.batch["response_mask"]
        
        # Get multi-reward tensors (check for multiple reward keys)
        algorithm_type = config.get("algorithm_type", "grpo") if config else "grpo"
        reward_weights = config.get("reward_weights", None) if config else None
        
        # Try to get multiple rewards from batch
        # Look for keys like "token_level_scores_*" or use "token_level_rewards" as fallback
        token_level_rewards_list = []
        reward_keys = [k for k in data.batch.keys() if k.startswith("token_level_scores_") or k.startswith("token_level_rewards_")]
        
        if len(reward_keys) > 0:
            # Multiple rewards found
            for key in sorted(reward_keys):
                token_level_rewards_list.append(data.batch[key])
        else:
            # Fallback to single reward (backward compatibility)
            token_level_rewards_list = [data.batch["token_level_rewards"]]
        
        # Convert reward_weights to tensor if provided
        reward_weights_tensor = None
        if reward_weights is not None:
            import torch
            device = token_level_rewards_list[0].device
            reward_weights_tensor = torch.tensor(reward_weights, dtype=torch.float32, device=device)
        
        advantages, returns = core_algos.compute_gdpo_outcome_advantage(
            token_level_rewards_per_func=token_level_rewards_list,
            response_mask=grpo_calculation_mask,
            index=data.non_tensor_batch["uid"],
            reward_weights=reward_weights_tensor,
            config=config,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator_name == "maestro":
        # MAESTRO: Meta-learning Adaptive Estimation of Scalarization Trade-offs
        grpo_calculation_mask = data.batch["response_mask"]
        
        # Get multi-reward tensors
        reward_keys = [k for k in data.batch.keys() if k.startswith("token_level_scores_") or k.startswith("token_level_rewards_")]
        
        if len(reward_keys) > 0:
            token_level_rewards_list = [data.batch[key] for key in sorted(reward_keys)]
        else:
            token_level_rewards_list = [data.batch["token_level_rewards"]]
        
        # Get Conductor weights from batch (should be computed by Conductor network)
        if "conductor_weights" not in data.batch:
            raise ValueError(
                "MAESTRO requires conductor_weights in batch. "
                "Ensure Conductor network is initialized and weights are computed."
            )
        conductor_weights = data.batch["conductor_weights"]
        
        advantages, returns = core_algos.compute_maestro_outcome_advantage(
            token_level_rewards_per_func=token_level_rewards_list,
            response_mask=grpo_calculation_mask,
            index=data.non_tensor_batch["uid"],
            conductor_weights=conductor_weights,
            config=config,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    else:
        # handle all other adv estimator type other than GAE and GRPO
        adv_estimator_fn = core_algos.get_adv_estimator_fn(adv_estimator)
        adv_kwargs = {
            "token_level_rewards": data.batch["token_level_rewards"],
            "response_mask": data.batch["response_mask"],
            "config": config,
        }
        if "uid" in data.non_tensor_batch:  # optional
            adv_kwargs["index"] = data.non_tensor_batch["uid"]
        if "reward_baselines" in data.batch:  # optional
            adv_kwargs["reward_baselines"] = data.batch["reward_baselines"]

        # calculate advantage estimator
        advantages, returns = adv_estimator_fn(**adv_kwargs)
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    return data


class RayPPOTrainer:
    """Distributed PPO trainer using Ray for scalable reinforcement learning.

    This trainer orchestrates distributed PPO training across multiple nodes and GPUs,
    managing actor rollouts, critic training, and reward computation with Ray backend.
    Supports various model architectures including FSDP, Megatron, vLLM, and SGLang integration.
    """

    # TODO: support each role have individual ray_worker_group_cls,
    # i.e., support different backend of different role
    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict[Role, WorkerType],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: type[RayWorkerGroup] = RayWorkerGroup,
        processor=None,
        reward_fn=None,
        val_reward_fn=None,
        train_dataset: Optional[Dataset] = None,
        val_dataset: Optional[Dataset] = None,
        collate_fn=None,
        train_sampler: Optional[Sampler] = None,
        device_name=None,
    ):
        """
        Initialize distributed PPO trainer with Ray backend.
        Note that this trainer runs on the driver process on a single CPU/GPU node.

        Args:
            config: Configuration object containing training parameters.
            tokenizer: Tokenizer used for encoding and decoding text.
            role_worker_mapping (dict[Role, WorkerType]): Mapping from roles to worker classes.
            resource_pool_manager (ResourcePoolManager): Manager for Ray resource pools.
            ray_worker_group_cls (RayWorkerGroup, optional): Class for Ray worker groups. Defaults to RayWorkerGroup.
            processor: Optional data processor, used for multimodal data
            reward_fn: Function for computing rewards during training.
            val_reward_fn: Function for computing rewards during validation.
            train_dataset (Optional[Dataset], optional): Training dataset. Defaults to None.
            val_dataset (Optional[Dataset], optional): Validation dataset. Defaults to None.
            collate_fn: Function to collate data samples into batches.
            train_sampler (Optional[Sampler], optional): Sampler for the training dataset. Defaults to None.
            device_name (str, optional): Device name for training (e.g., "cuda", "cpu"). Defaults to None.
        """

        # Store the tokenizer for text processing
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config
        self.reward_fn = reward_fn
        self.val_reward_fn = val_reward_fn

        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
        assert self.hybrid_engine, "Currently, only support hybrid engine"

        if self.hybrid_engine:
            assert Role.ActorRollout in role_worker_mapping or Role.ActorRolloutRef in role_worker_mapping, (
                f"{role_worker_mapping.keys()=}"
            )

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reference_policy = need_reference_policy(self.role_worker_mapping)
        # legacy reward model implementation
        self.use_rm = need_reward_model(self.role_worker_mapping)
        self.use_reward_loop = self.config.reward_model.use_reward_loop

        self.use_critic = need_critic(self.config)
        self.ray_worker_group_cls = ray_worker_group_cls
        self.device_name = device_name if device_name else self.config.trainer.device
        self.validation_generations_logger = ValidationGenerationsLogger(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
        )

        # if ref_in_actor is True, the reference policy will be actor without lora applied
        self.ref_in_actor = (
            config.actor_rollout_ref.model.get("lora_rank", 0) > 0
            or config.actor_rollout_ref.model.get("lora_adapter_path") is not None
        )

        # define in-reward KL control
        # kl loss control currently not suppoorted
        if self.config.algorithm.use_kl_in_reward:
            self.kl_ctrl_in_reward = core_algos.get_kl_controller(self.config.algorithm.kl_ctrl)

        # Initialize Conductor network for MAESTRO
        self.algorithm_type = self.config.algorithm.get("algorithm_type", "grpo")
        self.conductor = None
        self.conductor_optimizer = None
        self.conductor_update_buffer = []  # Buffer for meta-updates
        self.conductor_update_step = 0
        
        if self.algorithm_type == "maestro":
            from verl.trainer.ppo.conductor import ConductorNetwork
            
            maestro_config = self.config.algorithm.get("maestro_config", {})
            if not maestro_config:
                raise ValueError("maestro_config is required when algorithm_type='maestro'")
            
            hidden_dim = maestro_config.get("hidden_dim")
            num_rewards = maestro_config.get("num_rewards")
            if hidden_dim is None or num_rewards is None:
                raise ValueError("maestro_config must contain 'hidden_dim' and 'num_rewards'")
            
            self.conductor = ConductorNetwork(
                hidden_dim=hidden_dim,
                num_rewards=num_rewards,
                temperature=maestro_config.get("temperature", 1.0),
                learnable_temperature=maestro_config.get("learnable_temperature", True),
                min_prob=maestro_config.get("min_prob", 1e-4),
            )
            
            # Initialize optimizer for Conductor
            conductor_lr = maestro_config.get("conductor_lr", 5e-5)
            self.conductor_optimizer = torch.optim.AdamW(self.conductor.parameters(), lr=conductor_lr)
            self.conductor_entropy_coef = maestro_config.get("entropy_coef", 1e-3)
            self.conductor_meta_update_freq = maestro_config.get("meta_update_freq", 3)
            
            print(f"Initialized MAESTRO Conductor network: hidden_dim={hidden_dim}, num_rewards={num_rewards}")

        self.use_legacy_worker_impl = config.trainer.get("use_legacy_worker_impl", "auto")

        actor_policy_loss_cfg = self.config.actor_rollout_ref.actor.get("policy_loss", {})
        self.meta_enable = bool(actor_policy_loss_cfg.get("meta_enable", False))
        self.mcpo_enable = bool(actor_policy_loss_cfg.get("mcpo_enable", False))
        self.mcpo_resample_query = bool(actor_policy_loss_cfg.get("mcpo_resample_query", True))
        self.mcpo_support_ratio = float(actor_policy_loss_cfg.get("mcpo_support_ratio", 0.6))
        self._meta_source_to_id: dict[str, int] = {}
        self._meta_next_source_id = 0
        self.atomic_mcpo_enable = self.algorithm_type == "mcpo" or bool(
            actor_policy_loss_cfg.get("atomic_mcpo_enable", False)
        )
        self.atomic_mcpo_bank: MCPOAtomicTeacherBank | None = None
        if self.atomic_mcpo_enable:
            self.atomic_mcpo_bank = MCPOAtomicTeacherBank(actor_policy_loss_cfg, self.tokenizer)
            print(
                "[MCPO] atomic teacher bank + mutually augmented examples + token-level contrastive reverse KL "
                f"(topk={self.atomic_mcpo_bank.topk}, coef={actor_policy_loss_cfg.get('atomic_mcpo_coef', 0.1)}, "
                f"temperature={actor_policy_loss_cfg.get('atomic_mcpo_temperature', 0.05)}, "
                f"gpu={self.atomic_mcpo_bank.gpu_enable}, visible_gpus={self.atomic_mcpo_bank.visible_gpu_devices}, anchors={self.atomic_mcpo_bank.max_anchors_per_step})",
                flush=True,
            )
        self.dp_mcpo_enable = self._is_dp_mcpo_adv_estimator_cfg(self.config.algorithm.get("adv_estimator", ""))
        self.dp_mcpo_bank: SourceDrivenDPKnowledgeBank | None = None
        self._dp_mcpo_hparams_logged = False
        if self.dp_mcpo_enable:
            self.dp_mcpo_bank = self._build_dp_mcpo_bank()
        self.flow_mcpo_enable = self._is_flow_mcpo_adv_estimator_cfg(self.config.algorithm.get("adv_estimator", ""))
        self.flow_mcpo_bank: SourceDrivenDPKnowledgeBank | None = None
        self._flow_mcpo_source_stats: dict[int, dict[str, float]] = {}
        self._flow_mcpo_hparams_logged = False
        if self.flow_mcpo_enable:
            self.flow_mcpo_bank = self._build_flow_mcpo_bank()
        self.causal_mcpo_enable = self._is_causal_mcpo_adv_estimator_cfg(self.config.algorithm.get("adv_estimator", ""))
        self._causal_mcpo_hparams_logged = False
        self.dmc_grpo_enable = self._is_dmc_grpo_adv_estimator_cfg(self.config.algorithm.get("adv_estimator", ""))
        self.mdc_mcpo_enable = self._is_mdc_mcpo_adv_estimator_cfg(self.config.algorithm.get("adv_estimator", ""))
        self.crc_enable = self._is_crc_adv_estimator_cfg(self.config.algorithm.get("adv_estimator", ""))
        self._dmc_grpo_hparams_logged = False
        self._dmc_grpo_domain_proto: dict[int, torch.Tensor] = {}
        self._dmc_grpo_domain_seen: dict[int, int] = {}

        pl = self.config.actor_rollout_ref.actor.get("policy_loss", {})
        if self.crc_enable:
            print(
                "[CRC] GRPO advantage + one structured contrastive loss per PPO mini-batch (end-of-minibatch CL). "
                f"alpha_cl={pl.get('mdc_mcpo_cl_coef', 0.1)} gamma={pl.get('mdc_mcpo_cl_gamma', 0.5)} "
                f"tau={pl.get('mdc_mcpo_cl_temperature', 0.1)} proj_dim={pl.get('mdc_mcpo_proj_dim', 256)} "
                f"pos_thr={pl.get('mdc_mcpo_positive_reward_threshold', 0.0)} "
                f"crc_cl_end_minibatch={pl.get('crc_cl_end_minibatch', False)}",
                flush=True,
            )
        elif self.mdc_mcpo_enable:
            print(
                "[MDC-MCPO] GRPO advantage (no DMC scaling) + additive contrastive loss in actor. "
                f"alpha_cl={pl.get('mdc_mcpo_cl_coef', 0.1)} gamma={pl.get('mdc_mcpo_cl_gamma', 0.5)} "
                f"tau={pl.get('mdc_mcpo_cl_temperature', 0.1)} proj_dim={pl.get('mdc_mcpo_proj_dim', 256)} "
                f"pos_thr={pl.get('mdc_mcpo_positive_reward_threshold', 0.0)} "
                f"cl_pool_rollout_repr={pl.get('mdc_mcpo_cl_pool_use_rollout_repr', False)}",
                flush=True,
            )

        self._create_dataloader(train_dataset, val_dataset, collate_fn, train_sampler)

    @staticmethod
    def _normalize_adv_estimator_name(adv_estimator_cfg: Any) -> str:
        if isinstance(adv_estimator_cfg, AdvantageEstimator):
            return str(adv_estimator_cfg.value).strip().lower()
        name = str(adv_estimator_cfg).strip().lower()
        if "." in name:
            name = name.split(".")[-1]
        return name

    @classmethod
    def _is_dp_mcpo_adv_estimator_cfg(cls, adv_estimator_cfg: Any) -> bool:
        return cls._normalize_adv_estimator_name(adv_estimator_cfg) == AdvantageEstimator.DP_MCPO.value

    @classmethod
    def _is_flow_mcpo_adv_estimator_cfg(cls, adv_estimator_cfg: Any) -> bool:
        return cls._normalize_adv_estimator_name(adv_estimator_cfg) == AdvantageEstimator.FLOW_MCPO.value

    @classmethod
    def _is_causal_mcpo_adv_estimator_cfg(cls, adv_estimator_cfg: Any) -> bool:
        return cls._normalize_adv_estimator_name(adv_estimator_cfg) == AdvantageEstimator.CAUSAL_MCPO.value

    @classmethod
    def _is_mdc_mcpo_adv_estimator_cfg(cls, adv_estimator_cfg: Any) -> bool:
        return cls._normalize_adv_estimator_name(adv_estimator_cfg) == AdvantageEstimator.MDC_MCPO.value

    @classmethod
    def _is_crc_adv_estimator_cfg(cls, adv_estimator_cfg: Any) -> bool:
        return cls._normalize_adv_estimator_name(adv_estimator_cfg) == AdvantageEstimator.CRC.value

    @classmethod
    def _is_dmc_grpo_adv_estimator_cfg(cls, adv_estimator_cfg: Any) -> bool:
        name = cls._normalize_adv_estimator_name(adv_estimator_cfg)
        return name == AdvantageEstimator.DMC_GRPO.value

    def _build_dp_mcpo_bank(self) -> SourceDrivenDPKnowledgeBank:
        return SourceDrivenDPKnowledgeBank(
            momentum=float(self.config.algorithm.get("dp_mcpo_bank_momentum", 0.9)),
            count_decay=float(self.config.algorithm.get("dp_mcpo_count_decay", 0.999)),
            min_var=float(self.config.algorithm.get("dp_mcpo_min_var", 1e-4)),
            sd_temperature=float(self.config.algorithm.get("dp_mcpo_sd_temperature", 0.2)),
            use_source_triggered_birth=bool(self.config.algorithm.get("dp_mcpo_source_triggered_birth", True)),
        )

    def _build_flow_mcpo_bank(self) -> SourceDrivenDPKnowledgeBank:
        return SourceDrivenDPKnowledgeBank(
            momentum=float(self.config.algorithm.get("flow_mcpo_proto_momentum", 0.9)),
            count_decay=1.0,
            min_var=float(self.config.algorithm.get("flow_mcpo_min_var", 1e-4)),
            sd_temperature=float(self.config.algorithm.get("flow_mcpo_sd_temperature", 0.2)),
            use_source_triggered_birth=bool(self.config.algorithm.get("flow_mcpo_source_triggered_birth", True)),
        )

    def _ensure_source_id_tensor(self, batch: DataProto):
        """Ensure `batch.batch['source_id']` exists when meta-learning is enabled."""
        if not (
            self.meta_enable
            or self.mcpo_enable
            or self.dp_mcpo_enable
            or self.flow_mcpo_enable
            or self.causal_mcpo_enable
            or self.dmc_grpo_enable
            or self.mdc_mcpo_enable
            or self.crc_enable
        ):
            return
        if batch.batch is None:
            return
        if "source_id" in batch.batch:
            return
        if "data_source" not in batch.non_tensor_batch:
            return

        raw_sources = batch.non_tensor_batch["data_source"]
        if isinstance(raw_sources, np.ndarray):
            values = raw_sources.tolist()
        else:
            values = list(raw_sources)

        ids: list[int] = []
        for v in values:
            key = str(v)
            if key not in self._meta_source_to_id:
                self._meta_source_to_id[key] = self._meta_next_source_id
                self._meta_next_source_id += 1
            ids.append(self._meta_source_to_id[key])

        device = batch.batch["input_ids"].device if "input_ids" in batch.batch.keys() else None
        batch.batch["source_id"] = torch.as_tensor(ids, dtype=torch.long, device=device)

    def _create_dataloader(self, train_dataset, val_dataset, collate_fn, train_sampler: Optional[Sampler]):
        """
        Creates the train and validation dataloaders.
        """
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler

        if train_dataset is None:
            train_dataset = create_rl_dataset(
                self.config.data.train_files,
                self.config.data,
                self.tokenizer,
                self.processor,
                max_samples=self.config.data.get("train_max_samples", -1),
            )
        if val_dataset is None:
            val_dataset = create_rl_dataset(
                self.config.data.val_files,
                self.config.data,
                self.tokenizer,
                self.processor,
                max_samples=self.config.data.get("val_max_samples", -1),
            )
        self.train_dataset, self.val_dataset = train_dataset, val_dataset

        if train_sampler is None:
            train_sampler = create_rl_sampler(self.config.data, self.train_dataset)
        if collate_fn is None:
            from verl.utils.dataset.rl_dataset import collate_fn as default_collate_fn

            collate_fn = default_collate_fn

        num_workers = self.config.data["dataloader_num_workers"]

        # Support GroupedBatchSampler (batch_sampler mode)
        from verl.utils.dataset.grouped_sampler import GroupedBatchSampler
        
        if isinstance(train_sampler, GroupedBatchSampler):
            # Use custom wrapper to ensure GroupedBatchSampler works correctly
            print("=" * 60)
            print("Creating train dataloader with GroupedBatchSampler (batch_sampler mode)")
            print("This ensures each batch contains samples from the same data_source")
            print(f"GroupedBatchSampler type: {type(train_sampler)}")
            print(f"GroupedBatchSampler batch_size: {train_sampler.batch_size}")
            print(f"GroupedBatchSampler group_key: {train_sampler.group_key}")
            print("=" * 60)
            
            # Use custom wrapper that manually iterates GroupedBatchSampler
            from verl.utils.dataset.grouped_dataloader import GroupedDataLoaderWrapper
            
            self.train_dataloader = GroupedDataLoaderWrapper(
                dataset=self.train_dataset,
                batch_sampler=train_sampler,
                num_workers=num_workers,
                collate_fn=collate_fn,
            )
            print(f"Successfully created GroupedDataLoaderWrapper")
            print(f"DataLoader length: {len(self.train_dataloader)}")
            
            # Verify first few batches
            print("Verifying first 3 batches from GroupedBatchSampler...")
            batch_iter = iter(self.train_dataloader)
            for i in range(min(3, len(self.train_dataloader))):
                try:
                    batch = next(batch_iter)
                    # batch might be a dict or DataProto, check both
                    if isinstance(batch, dict):
                        if 'data_source' in batch:
                            data_sources = batch['data_source']
                            if isinstance(data_sources, (list, np.ndarray)):
                                if isinstance(data_sources, list):
                                    data_sources = np.array(data_sources)
                                unique_sources = np.unique(data_sources)
                                if len(unique_sources) == 1:
                                    print(f"  ✓ Batch {i}: Single data_source '{unique_sources[0]}' ({len(data_sources)} samples)")
                                else:
                                    source_counts = dict(zip(*np.unique(data_sources, return_counts=True)))
                                    print(f"  ✗ Batch {i}: Multiple data_sources: {source_counts}")
                            else:
                                print(f"  ⚠ Batch {i}: data_source type is {type(data_sources)}")
                        else:
                            print(f"  ⚠ Batch {i}: No 'data_source' key in batch dict")
                    elif hasattr(batch, 'non_tensor_batch') and 'data_source' in batch.non_tensor_batch:
                        data_sources = batch.non_tensor_batch['data_source']
                        if isinstance(data_sources, np.ndarray):
                            unique_sources = np.unique(data_sources)
                            if len(unique_sources) == 1:
                                print(f"  ✓ Batch {i}: Single data_source '{unique_sources[0]}' ({len(data_sources)} samples)")
                            else:
                                source_counts = dict(zip(*np.unique(data_sources, return_counts=True)))
                                print(f"  ✗ Batch {i}: Multiple data_sources: {source_counts}")
                        else:
                            print(f"  ⚠ Batch {i}: data_source type is {type(data_sources)}")
                    else:
                        print(f"  ⚠ Batch {i}: Batch type is {type(batch)}, no data_source field found")
                except StopIteration:
                    break
                except Exception as e:
                    print(f"  ✗ Batch {i}: Error verifying batch: {e}")
                    import traceback
                    traceback.print_exc()
                    break
            print("=" * 60)
        else:
            # Use regular sampler mode
            self.train_dataloader = StatefulDataLoader(
                dataset=self.train_dataset,
                batch_size=self.config.data.get("gen_batch_size", self.config.data.train_batch_size),
                num_workers=num_workers,
                drop_last=True,
                collate_fn=collate_fn,
                sampler=train_sampler,
            )

        val_batch_size = self.config.data.val_batch_size  # Prefer config value if set
        if val_batch_size is None:
            val_batch_size = len(self.val_dataset)

        self.val_dataloader = StatefulDataLoader(
            dataset=self.val_dataset,
            batch_size=val_batch_size,
            num_workers=num_workers,
            shuffle=self.config.data.get("validation_shuffle", True),
            drop_last=False,
            collate_fn=collate_fn,
        )

        assert len(self.train_dataloader) >= 1, "Train dataloader is empty!"
        assert len(self.val_dataloader) >= 1, "Validation dataloader is empty!"

        print(
            f"Size of train dataloader: {len(self.train_dataloader)}, Size of val dataloader: "
            f"{len(self.val_dataloader)}"
        )

        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs

        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps

        self.total_training_steps = total_training_steps
        print(f"Total training steps: {self.total_training_steps}")

        try:
            OmegaConf.set_struct(self.config, True)
            with open_dict(self.config):
                if OmegaConf.select(self.config, "actor_rollout_ref.actor.optim"):
                    self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
                if OmegaConf.select(self.config, "critic.optim"):
                    self.config.critic.optim.total_training_steps = total_training_steps
        except Exception as e:
            print(f"Warning: Could not set total_training_steps in config. Structure missing? Error: {e}")

    def _dump_generations(self, inputs, outputs, gts, scores, reward_extra_infos_dict, dump_path):
        """Dump rollout/validation samples as JSONL."""
        os.makedirs(dump_path, exist_ok=True)
        filename = os.path.join(dump_path, f"{self.global_steps}.jsonl")

        n = len(inputs)
        base_data = {
            "input": inputs,
            "output": outputs,
            "gts": gts,
            "score": scores,
            "step": [self.global_steps] * n,
        }

        for k, v in reward_extra_infos_dict.items():
            if len(v) == n:
                base_data[k] = v

        def _to_jsonable(val):
            if isinstance(val, torch.Tensor):
                return val.item() if val.numel() == 1 else val.detach().cpu().tolist()
            if isinstance(val, np.generic):
                return val.item()
            if isinstance(val, np.ndarray):
                return val.tolist()
            if isinstance(val, dict):
                return {str(dk): _to_jsonable(dv) for dk, dv in val.items()}
            if isinstance(val, (list, tuple)):
                return [_to_jsonable(x) for x in val]
            return val

        lines = []
        for i in range(n):
            entry = {k: _to_jsonable(v[i]) for k, v in base_data.items()}
            lines.append(json.dumps(entry, ensure_ascii=False))

        with open(filename, "w") as f:
            f.write("\n".join(lines) + "\n")

        print(f"Dumped generations to {filename}")

    def _log_rollout_data(
        self, batch: DataProto, reward_extra_infos_dict: dict, timing_raw: dict, rollout_data_dir: str
    ):
        """Log rollout data to disk.
        Args:
            batch (DataProto): The batch containing rollout data
            reward_extra_infos_dict (dict): Additional reward information to log
            timing_raw (dict): Timing information for profiling
            rollout_data_dir (str): Directory path to save the rollout data
        """
        with marked_timer("dump_rollout_generations", timing_raw, color="green"):
            inputs = self.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)
            outputs = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
            scores = batch.batch["token_level_scores"].sum(-1).cpu().tolist()
            sample_gts = [item.non_tensor_batch.get("reward_model", {}).get("ground_truth", None) for item in batch]

            reward_extra_infos_to_dump = reward_extra_infos_dict.copy()
            if "request_id" in batch.non_tensor_batch:
                reward_extra_infos_dict.setdefault(
                    "request_id",
                    batch.non_tensor_batch["request_id"].tolist(),
                )

            self._dump_generations(
                inputs=inputs,
                outputs=outputs,
                gts=sample_gts,
                scores=scores,
                reward_extra_infos_dict=reward_extra_infos_to_dump,
                dump_path=rollout_data_dir,
            )

    def _maybe_log_val_generations(self, inputs, outputs, scores):
        """Log a table of validation samples to the configured logger (wandb or swanlab)"""

        generations_to_log = self.config.trainer.log_val_generations

        if generations_to_log == 0:
            return

        import numpy as np

        # Create tuples of (input, output, score) and sort by input text
        samples = list(zip(inputs, outputs, scores, strict=True))
        samples.sort(key=lambda x: x[0])  # Sort by input text

        # Use fixed random seed for deterministic shuffling
        rng = np.random.RandomState(42)
        rng.shuffle(samples)

        # Take first N samples after shuffling
        samples = samples[:generations_to_log]

        # Log to each configured logger
        self.validation_generations_logger.log(self.config.trainer.logger, samples, self.global_steps)

    def _compute_or_extract_reward(
        self,
        batch: DataProto,
        reward_fn=None,
        return_dict: bool = False,
        sum_reward: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]] | torch.Tensor | dict[str, Any]:
        """
        Compute or extract reward from batch.

        When use_reward_loop=True, rewards are already computed during generate_sequences
        and stored in rm_scores. This method directly extracts them instead of calling
        reward functions which would only perform format conversion.

        Args:
            batch: DataProto containing the batch data
            reward_fn: Reward function to use if rm_scores doesn't exist (for training/validation)
            return_dict: Whether to return dict format with reward_extra_info (for validation)
            sum_reward: Whether to sum reward tensor along last dimension (for REMAX baseline)

        Returns:
            If return_dict=True: dict with "reward_tensor" and "reward_extra_info"
            If return_dict=False and sum_reward=True: summed reward_tensor (1D tensor)
            If return_dict=False and sum_reward=False: reward_tensor (2D tensor)
        """
        # When rm_scores already exists, extract it directly (format conversion only)
        if "rm_scores" in batch.batch.keys():
            reward_tensor = batch.batch["rm_scores"]
            if sum_reward:
                reward_tensor = reward_tensor.sum(dim=-1)

            if return_dict:
                # Extract reward_extra_info if available
                reward_extra_keys = batch.meta_info.get("reward_extra_keys", [])
                reward_extra_info = (
                    {key: batch.non_tensor_batch[key] for key in reward_extra_keys} if reward_extra_keys else {}
                )
                return {"reward_tensor": reward_tensor, "reward_extra_info": reward_extra_info}
            else:
                # If sum_reward=True, only return tensor (for REMAX baseline)
                if sum_reward:
                    return reward_tensor
                # Otherwise, return tuple with reward_extra_info (for training loop)
                reward_extra_keys = batch.meta_info.get("reward_extra_keys", [])
                reward_extra_infos_dict = (
                    {key: batch.non_tensor_batch[key] for key in reward_extra_keys} if reward_extra_keys else {}
                )
                return reward_tensor, reward_extra_infos_dict

        # Otherwise, compute reward using reward_fn
        if reward_fn is None:
            raise ValueError("reward_fn must be provided when rm_scores is not available.")

        if return_dict:
            result = reward_fn(batch, return_dict=True)
            reward_tensor = result["reward_tensor"]
            if sum_reward:
                reward_tensor = reward_tensor.sum(dim=-1)
            reward_extra_info = result.get("reward_extra_info", {})
            return {"reward_tensor": reward_tensor, "reward_extra_info": reward_extra_info}
        else:
            reward_tensor, reward_extra_infos_dict = compute_reward(batch, reward_fn)
            if sum_reward:
                reward_tensor = reward_tensor.sum(dim=-1)
            return reward_tensor, reward_extra_infos_dict

    def _get_gen_batch(self, batch: DataProto) -> DataProto:
        reward_model_keys = set({"data_source", "reward_model", "extra_info", "uid"}) & batch.non_tensor_batch.keys()

        # IMPORTANT:
        # DataProto.pop() returns the *popped-out subset*, not the remaining DataProto.
        # Using pop() with empty tensor keys will produce a DataProto with batch=None, which breaks generation.
        #
        # For synchronous rollout, drop reward-model-only keys to reduce payload.
        # For async agent loop, keep reward model keys for scoring.
        if self.async_rollout_mode:
            return batch.select(deepcopy=False)

        non_tensor_keys_to_keep = list(set(batch.non_tensor_batch.keys()) - reward_model_keys)
        return batch.select(non_tensor_batch_keys=non_tensor_keys_to_keep, deepcopy=False)

    def _get_val_repr_types(self) -> list[str]:
        raw_repr_types = self.config.trainer.get("val_tsne_repr_types", None)
        if raw_repr_types is None:
            repr_types = ["embed"]
            if bool(self.config.trainer.get("val_tsne_collect_last_layer", False)):
                repr_types.append("last_layer")
            if bool(self.config.trainer.get("val_tsne_collect_log_prob", False)):
                repr_types.append("log_prob")
        elif isinstance(raw_repr_types, str):
            text = raw_repr_types.strip()
            if text.startswith("[") and text.endswith("]"):
                text = text[1:-1]
            repr_types = [item.strip().strip("'\"") for item in text.split(",") if item.strip()]
        else:
            repr_types = [str(item).strip() for item in raw_repr_types]

        normalized = []
        for repr_type in repr_types:
            key = self._normalize_repr_type(repr_type)
            if key in {"embed", "last_layer", "log_prob"} and key not in normalized:
                normalized.append(key)
        # Convenience: always include embedding repr by default, so val t-SNE can show
        # both low-level (embed) and high-level (last_layer) geometry in one run.
        # Can be disabled via trainer.val_tsne_always_include_embed=False.
        always_include_embed = bool(self.config.trainer.get("val_tsne_always_include_embed", True))
        if always_include_embed and "embed" not in normalized:
            normalized.insert(0, "embed")
        return normalized or ["embed"]

    @staticmethod
    def _normalize_repr_type(repr_type: str) -> str:
        key = str(repr_type).lower().strip()
        if key == "embedding":
            key = "embed"
        elif key in {"logit", "output"}:
            key = "log_prob"
        return key

    def _extract_val_sequence_repr(self, test_batch_padded: DataProto, repr_type: str) -> np.ndarray:
        repr_type = self._normalize_repr_type(repr_type)
        if repr_type == "embed":
            repr_dp = self.actor_rollout_wg.compute_sequence_representations(test_batch_padded)
            seq_repr = repr_dp.batch["seq_repr"]
        elif repr_type == "last_layer":
            repr_dp = self.actor_rollout_wg.compute_sequence_representations_last_layer(test_batch_padded)
            seq_repr = repr_dp.batch["seq_repr_last_layer"]
        elif repr_type == "log_prob":
            repr_dp = self.actor_rollout_wg.compute_sequence_representations_log_prob(test_batch_padded)
            seq_repr = repr_dp.batch["seq_repr_log_prob"]
        else:
            raise ValueError(f"Unsupported val repr_type: {repr_type}")

        if isinstance(seq_repr, torch.Tensor):
            return seq_repr.cpu().numpy()
        return np.asarray(seq_repr)

    def _extract_train_sequence_repr(self, batch: DataProto, repr_type: str) -> torch.Tensor:
        repr_type = self._normalize_repr_type(repr_type)

        candidate_batch_keys = ["input_ids", "attention_mask", "position_ids", "prompts", "responses", "response_mask"]
        select_batch_keys = [k for k in candidate_batch_keys if k in batch.batch.keys()]
        non_tensor_select_keys = ["multi_modal_inputs"] if "multi_modal_inputs" in batch.non_tensor_batch.keys() else []
        repr_batch = batch.select(
            batch_keys=select_batch_keys,
            non_tensor_batch_keys=non_tensor_select_keys,
            deepcopy=False,
        )

        if repr_type == "embed":
            repr_dp = self.actor_rollout_wg.compute_sequence_representations(repr_batch)
            seq_repr = repr_dp.batch["seq_repr"]
        elif repr_type == "last_layer":
            repr_dp = self.actor_rollout_wg.compute_sequence_representations_last_layer(repr_batch)
            seq_repr = repr_dp.batch["seq_repr_last_layer"]
        elif repr_type == "log_prob":
            repr_dp = self.actor_rollout_wg.compute_sequence_representations_log_prob(repr_batch)
            seq_repr = repr_dp.batch["seq_repr_log_prob"]
        else:
            raise ValueError(f"Unsupported DP-MCPO repr_type: {repr_type}")

        if isinstance(seq_repr, torch.Tensor):
            return seq_repr.to(dtype=torch.float32)
        return torch.as_tensor(np.asarray(seq_repr), dtype=torch.float32)

    def _flow_mcpo_source_zscore_prompt_values(
        self,
        values: torch.Tensor,
        prompt_source_id: torch.Tensor,
        stat_name: str,
        epsilon: float = 1e-6,
    ) -> torch.Tensor:
        """Normalize prompt-level reliability signals with source-specific EMA stats."""
        values = values.to(dtype=torch.float32)
        prompt_source_id = prompt_source_id.to(dtype=torch.long, device=values.device)
        if values.numel() == 0:
            return values

        momentum = float(self.config.algorithm.get("flow_mcpo_source_stat_momentum", 0.9))
        min_var = float(self.config.algorithm.get("flow_mcpo_min_var", 1e-4))
        normalized = torch.zeros_like(values, dtype=torch.float32)

        for sid_tensor in torch.unique(prompt_source_id):
            sid = int(sid_tensor.item())
            idx = torch.nonzero(prompt_source_id == sid_tensor, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                continue

            sid_vals = values.index_select(0, idx).detach().to(torch.float32)
            batch_mean = float(sid_vals.mean().item())
            batch_var = float(sid_vals.var(unbiased=False).item()) if sid_vals.numel() > 1 else 1.0
            batch_var = max(batch_var, min_var)

            state = self._flow_mcpo_source_stats.setdefault(sid, {})
            mean_key = f"{stat_name}_mean"
            var_key = f"{stat_name}_var"

            if mean_key in state and var_key in state:
                ref_mean = float(state[mean_key])
                ref_var = max(float(state[var_key]), min_var)
                normalized[idx] = (values.index_select(0, idx) - ref_mean) / (ref_var**0.5 + epsilon)
                state[mean_key] = momentum * ref_mean + (1.0 - momentum) * batch_mean
                state[var_key] = momentum * ref_var + (1.0 - momentum) * batch_var
            else:
                if sid_vals.numel() > 1:
                    normalized[idx] = (values.index_select(0, idx) - batch_mean) / (batch_var**0.5 + epsilon)
                else:
                    normalized[idx] = 0.0
                state[mean_key] = batch_mean
                state[var_key] = batch_var

        return normalized

    def _compute_causal_mcpo_meta_scores(self, batch: DataProto, metrics: dict[str, Any]) -> None:
        """Compute intervention-aware causal confidence for actor-side auxiliary supervision."""
        if not self.causal_mcpo_enable:
            return
        if "uid" not in batch.non_tensor_batch:
            raise ValueError("Causal-MCPO requires uid in batch.non_tensor_batch for prompt-level aggregation")
        if "source_id" not in batch.batch:
            raise ValueError("Causal-MCPO requires source_id in batch. Ensure data_source is provided by dataset.")
        if "token_level_rewards" not in batch.batch:
            raise ValueError("Causal-MCPO requires token_level_rewards before meta score computation.")

        repr_type = self.config.algorithm.get("causal_mcpo_repr_type", "last_layer")
        seq_repr = self._extract_train_sequence_repr(batch=batch, repr_type=repr_type)
        seq_repr_device = batch.batch["token_level_rewards"].device
        seq_repr = seq_repr.to(device=seq_repr_device, dtype=torch.float32)

        source_id = batch.batch["source_id"].to(device=seq_repr_device, dtype=torch.long).reshape(-1)
        if source_id.size(0) != seq_repr.size(0):
            raise ValueError(
                f"Causal-MCPO source_id and seq_repr size mismatch: {source_id.size(0)} vs {seq_repr.size(0)}"
            )

        seq_rewards = batch.batch["token_level_rewards"].sum(dim=-1).to(device=seq_repr_device, dtype=torch.float32).reshape(-1)
        group_idx = core_algos.as_torch_index(batch.non_tensor_batch["uid"], device=seq_repr_device)
        if group_idx.numel() != seq_repr.size(0):
            raise ValueError(
                f"Causal-MCPO uid/group index size mismatch: {group_idx.numel()} vs {seq_repr.size(0)}"
            )

        scores = compute_causal_mcpo_scores(
            seq_repr=seq_repr,
            source_id=source_id,
            group_idx=group_idx,
            seq_rewards=seq_rewards,
            mask_temperature=float(self.config.algorithm.get("causal_mcpo_mask_temperature", 1.0)),
            proto_temperature=float(self.config.algorithm.get("causal_mcpo_proto_temperature", 0.2)),
            confidence_mix=float(self.config.algorithm.get("causal_mcpo_confidence_mix", 0.5)),
        )

        num_prompts = int(group_idx.max().item()) + 1 if group_idx.numel() > 0 else 0
        if num_prompts <= 0:
            return

        ones = torch.ones((group_idx.size(0),), device=seq_repr_device, dtype=torch.float32)
        counts = torch.zeros((num_prompts,), device=seq_repr_device, dtype=torch.float32).index_add_(0, group_idx, ones)
        prompt_conf = torch.zeros((num_prompts,), device=seq_repr_device, dtype=torch.float32).index_add_(
            0, group_idx, scores.confidence.to(torch.float32)
        )
        prompt_conf = prompt_conf / counts.clamp(min=1.0)

        batch.batch["causal_mcpo_confidence"] = scores.confidence.to(device=seq_repr_device, dtype=torch.float32)

        inter_valid_ratio = (
            float(scores.inter_valid.to(dtype=torch.float32).mean().item()) if scores.inter_valid.numel() > 0 else 0.0
        )
        metrics["causal_mcpo/meta_repr_type_id"] = float({"embed": 0, "last_layer": 1, "log_prob": 2}.get(
            self._normalize_repr_type(repr_type), -1
        ))
        metrics["causal_mcpo/num_prompts"] = float(num_prompts)
        metrics["causal_mcpo/pseudo_num_classes"] = float(scores.num_pseudo_classes)
        metrics["causal_mcpo/confidence_mean"] = float(scores.confidence.mean().item())
        metrics["causal_mcpo/confidence_std"] = float(scores.confidence.std(unbiased=False).item())
        metrics["causal_mcpo/base_prob_mean"] = float(scores.base_prob.mean().item())
        metrics["causal_mcpo/intra_prob_mean"] = float(scores.intra_prob.mean().item())
        metrics["causal_mcpo/inter_prob_mean"] = float(scores.inter_prob.mean().item())
        metrics["causal_mcpo/intra_agree_mean"] = float(scores.intra_agree.mean().item())
        metrics["causal_mcpo/inter_agree_mean"] = float(scores.inter_agree.mean().item())
        metrics["causal_mcpo/inter_valid_ratio"] = inter_valid_ratio
        metrics["causal_mcpo/prompt_conf_mean"] = float(prompt_conf.mean().item())

        if not self._causal_mcpo_hparams_logged:
            metrics["causal_mcpo/hparam_mask_temperature"] = float(
                self.config.algorithm.get("causal_mcpo_mask_temperature", 1.0)
            )
            metrics["causal_mcpo/hparam_proto_temperature"] = float(
                self.config.algorithm.get("causal_mcpo_proto_temperature", 0.2)
            )
            metrics["causal_mcpo/hparam_confidence_mix"] = float(
                self.config.algorithm.get("causal_mcpo_confidence_mix", 0.5)
            )
            self._causal_mcpo_hparams_logged = True

    def _compute_flow_mcpo_meta_scores(self, batch: DataProto, metrics: dict[str, Any]) -> None:
        if not self.flow_mcpo_enable:
            return
        if self.flow_mcpo_bank is None:
            raise RuntimeError("Flow-MCPO enabled but knowledge bank is not initialized")
        if "uid" not in batch.non_tensor_batch:
            raise ValueError("Flow-MCPO requires uid in batch.non_tensor_batch for prompt-level aggregation")
        if "source_id" not in batch.batch:
            raise ValueError("Flow-MCPO requires source_id in batch. Ensure data_source is provided by dataset.")

        repr_type = self.config.algorithm.get(
            "flow_mcpo_repr_type",
            self.config.actor_rollout_ref.actor.policy_loss.get("flow_mcpo_repr_type", "last_layer"),
        )
        seq_repr = self._extract_train_sequence_repr(batch=batch, repr_type=repr_type)
        seq_repr_device = batch.batch["token_level_rewards"].device
        seq_repr = seq_repr.to(device=seq_repr_device, dtype=torch.float32)

        source_id = batch.batch["source_id"].to(device=seq_repr_device, dtype=torch.long)
        if source_id.size(0) != seq_repr.size(0):
            raise ValueError(
                f"Flow-MCPO source_id and seq_repr size mismatch: {source_id.size(0)} vs {seq_repr.size(0)}"
            )

        _, pc_scores, sd_scores, score_metrics = self.flow_mcpo_bank.update_and_score(
            seq_repr=seq_repr,
            source_id=source_id,
        )

        group_idx = core_algos.as_torch_index(batch.non_tensor_batch["uid"], device=seq_repr_device)
        num_prompts = int(group_idx.max().item()) + 1 if group_idx.numel() > 0 else 0
        if num_prompts <= 0:
            return

        ones = torch.ones((group_idx.size(0),), device=seq_repr_device, dtype=torch.float32)
        counts = torch.zeros((num_prompts,), device=seq_repr_device, dtype=torch.float32).index_add_(0, group_idx, ones)

        prompt_repr = torch.zeros((num_prompts, seq_repr.size(1)), device=seq_repr_device, dtype=torch.float32)
        prompt_repr.index_add_(0, group_idx, seq_repr)
        prompt_repr = prompt_repr / counts.unsqueeze(-1).clamp(min=1.0)

        prompt_pc = torch.zeros((num_prompts,), device=seq_repr_device, dtype=torch.float32).index_add_(
            0, group_idx, pc_scores.to(torch.float32)
        )
        prompt_pc = prompt_pc / counts.clamp(min=1.0)

        prompt_sd = torch.zeros((num_prompts,), device=seq_repr_device, dtype=torch.float32).index_add_(
            0, group_idx, sd_scores.to(torch.float32)
        )
        prompt_sd = prompt_sd / counts.clamp(min=1.0)

        prompt_source_id = torch.empty((num_prompts,), device=seq_repr_device, dtype=torch.long)
        for prompt_idx in range(num_prompts):
            first = torch.nonzero(group_idx == prompt_idx, as_tuple=False).squeeze(-1)[0]
            prompt_source_id[prompt_idx] = source_id[first]

        z_pc = self._flow_mcpo_source_zscore_prompt_values(prompt_pc, prompt_source_id, "pc")
        z_sd = self._flow_mcpo_source_zscore_prompt_values(prompt_sd, prompt_source_id, "sd")

        pc_coef = float(self.config.algorithm.get("flow_mcpo_pc_coef", 1.0))
        sd_coef = float(self.config.algorithm.get("flow_mcpo_sd_coef", 1.0))
        beta = float(self.config.algorithm.get("flow_mcpo_beta", 1.0))
        delta_clip = float(self.config.algorithm.get("flow_mcpo_delta_clip", 2.0))

        prompt_meta_target = pc_coef * z_pc + sd_coef * z_sd

        prompt_dp = DataProto.from_dict(
            tensors={
                "flow_mcpo_prompt_repr": prompt_repr.detach().cpu(),
                "source_id": prompt_source_id.detach().cpu(),
            }
        )
        log_z_dp = self.actor_rollout_wg.compute_flow_mcpo_log_z(prompt_dp)
        prompt_log_z = log_z_dp.batch["flow_mcpo_log_z"]
        if not isinstance(prompt_log_z, torch.Tensor):
            prompt_log_z = torch.as_tensor(np.asarray(prompt_log_z), dtype=torch.float32)
        prompt_log_z = prompt_log_z.to(device=seq_repr_device, dtype=torch.float32).reshape(-1)
        if prompt_log_z.numel() != num_prompts:
            raise ValueError(
                f"Flow-MCPO prompt_log_z size mismatch: expected {num_prompts}, got {prompt_log_z.numel()}"
            )

        prompt_delta = prompt_meta_target - prompt_log_z
        prompt_scale = torch.exp(torch.clamp(beta * prompt_delta, min=-delta_clip, max=delta_clip))

        batch.batch["flow_mcpo_pc_scores"] = pc_scores.to(device=seq_repr_device, dtype=torch.float32)
        batch.batch["flow_mcpo_sd_scores"] = sd_scores.to(device=seq_repr_device, dtype=torch.float32)
        batch.batch["flow_mcpo_prompt_repr"] = prompt_repr.index_select(0, group_idx).to(
            device=seq_repr_device, dtype=torch.float32
        )
        batch.batch["flow_mcpo_meta_target"] = prompt_meta_target.index_select(0, group_idx).to(
            device=seq_repr_device, dtype=torch.float32
        )
        batch.batch["flow_mcpo_log_z"] = prompt_log_z.index_select(0, group_idx).to(
            device=seq_repr_device, dtype=torch.float32
        )
        batch.batch["flow_mcpo_scale"] = prompt_scale.index_select(0, group_idx).to(
            device=seq_repr_device, dtype=torch.float32
        )

        metrics["flow_mcpo/meta_repr_type_id"] = float({"embed": 0, "last_layer": 1, "log_prob": 2}.get(
            self._normalize_repr_type(repr_type), -1
        ))
        metrics["flow_mcpo/num_prompts"] = float(num_prompts)
        metrics["flow_mcpo/source_stats_live"] = float(len(self._flow_mcpo_source_stats))
        metrics["flow_mcpo/bank_num_clusters_live"] = float(self.flow_mcpo_bank.num_clusters)
        metrics["flow_mcpo/sample_pc_mean"] = float(pc_scores.mean().item())
        metrics["flow_mcpo/sample_sd_mean"] = float(sd_scores.mean().item())
        metrics["flow_mcpo/prompt_pc_mean"] = float(prompt_pc.mean().item())
        metrics["flow_mcpo/prompt_sd_mean"] = float(prompt_sd.mean().item())
        metrics["flow_mcpo/meta_target_mean"] = float(prompt_meta_target.mean().item())
        metrics["flow_mcpo/log_z_mean"] = float(prompt_log_z.mean().item())
        metrics["flow_mcpo/delta_mean"] = float(prompt_delta.mean().item())
        metrics["flow_mcpo/scale_mean"] = float(prompt_scale.mean().item())
        metrics["flow_mcpo/scale_min"] = float(prompt_scale.min().item())
        metrics["flow_mcpo/scale_max"] = float(prompt_scale.max().item())
        if not self._flow_mcpo_hparams_logged:
            metrics["flow_mcpo/hparam_beta"] = beta
            metrics["flow_mcpo/hparam_delta_clip"] = delta_clip
            metrics["flow_mcpo/hparam_pc_coef"] = pc_coef
            metrics["flow_mcpo/hparam_sd_coef"] = sd_coef
            self._flow_mcpo_hparams_logged = True

    def _compute_dmc_grpo_meta_scores(self, batch: DataProto, metrics: dict[str, Any]) -> None:
        """Compute DMC-GRPO metacognitive score and write sequence-level scale into batch."""
        if not self.dmc_grpo_enable:
            return
        if "uid" not in batch.non_tensor_batch:
            raise ValueError("DMC-GRPO requires uid in batch.non_tensor_batch for prompt-level aggregation")
        if "source_id" not in batch.batch:
            raise ValueError("DMC-GRPO requires source_id in batch. Ensure data_source is provided by dataset.")
        if "token_level_rewards" not in batch.batch:
            raise ValueError("DMC-GRPO requires token_level_rewards before meta score computation.")

        repr_type = self.config.algorithm.get("dmc_grpo_repr_type", "last_layer")
        seq_repr = self._extract_train_sequence_repr(batch=batch, repr_type=repr_type)
        seq_repr_device = batch.batch["token_level_rewards"].device
        seq_repr = seq_repr.to(device=seq_repr_device, dtype=torch.float32)
        seq_repr = torch.nn.functional.normalize(seq_repr, p=2, dim=-1)

        source_id = batch.batch["source_id"].to(device=seq_repr_device, dtype=torch.long).reshape(-1)
        if source_id.size(0) != seq_repr.size(0):
            raise ValueError(
                f"DMC-GRPO source_id and seq_repr size mismatch: {source_id.size(0)} vs {seq_repr.size(0)}"
            )

        group_idx = core_algos.as_torch_index(batch.non_tensor_batch["uid"], device=seq_repr_device).reshape(-1)
        if group_idx.numel() != seq_repr.size(0):
            raise ValueError(
                f"DMC-GRPO uid/group index size mismatch: {group_idx.numel()} vs {seq_repr.size(0)}"
            )

        seq_rewards = batch.batch["token_level_rewards"].sum(dim=-1).to(device=seq_repr_device, dtype=torch.float32).reshape(-1)
        positive_threshold = float(self.config.algorithm.get("dmc_grpo_positive_reward_threshold", 0.0))
        pos_mask = seq_rewards > positive_threshold
        neg_mask = ~pos_mask

        num_samples = int(seq_repr.size(0))
        num_prompts = int(group_idx.max().item()) + 1 if group_idx.numel() > 0 else 0
        if num_samples <= 0 or num_prompts <= 0:
            return

        default_center = seq_repr.mean(dim=0)
        if bool(pos_mask.any()):
            global_pos_center = seq_repr[pos_mask].mean(dim=0)
        else:
            global_pos_center = default_center
        if bool(neg_mask.any()):
            global_neg_center = seq_repr[neg_mask].mean(dim=0)
        else:
            global_neg_center = default_center

        s_prompt = torch.zeros((num_samples,), device=seq_repr_device, dtype=torch.float32)
        prompt_pos_total = 0
        for prompt_idx in range(num_prompts):
            idx = torch.nonzero(group_idx == prompt_idx, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                continue
            prompt_pos_idx = idx[pos_mask[idx]]
            prompt_neg_idx = idx[~pos_mask[idx]]
            prompt_pos_total += int(prompt_pos_idx.numel())

            prompt_pos_center = (
                seq_repr.index_select(0, prompt_pos_idx).mean(dim=0)
                if prompt_pos_idx.numel() > 0
                else global_pos_center
            )
            prompt_neg_center = (
                seq_repr.index_select(0, prompt_neg_idx).mean(dim=0)
                if prompt_neg_idx.numel() > 0
                else global_neg_center
            )
            row_repr = seq_repr.index_select(0, idx)
            prompt_score = (row_repr * prompt_pos_center.unsqueeze(0)).sum(dim=-1) - (
                row_repr * prompt_neg_center.unsqueeze(0)
            ).sum(dim=-1)
            s_prompt.index_copy_(0, idx, prompt_score)

        proto_momentum = float(self.config.algorithm.get("dmc_grpo_proto_momentum", 0.9))
        for sid_tensor in torch.unique(source_id):
            sid = int(sid_tensor.item())
            sid_idx = torch.nonzero(source_id == sid_tensor, as_tuple=False).squeeze(-1)
            if sid_idx.numel() == 0:
                continue
            sid_pos_idx = sid_idx[pos_mask[sid_idx]]
            update_idx = sid_pos_idx if sid_pos_idx.numel() > 0 else sid_idx
            batch_proto = seq_repr.index_select(0, update_idx).mean(dim=0)
            batch_proto = torch.nn.functional.normalize(batch_proto.unsqueeze(0), p=2, dim=-1).squeeze(0)

            if sid in self._dmc_grpo_domain_proto:
                prev_proto = self._dmc_grpo_domain_proto[sid].to(device=seq_repr_device, dtype=torch.float32)
                merged_proto = proto_momentum * prev_proto + (1.0 - proto_momentum) * batch_proto
                merged_proto = torch.nn.functional.normalize(merged_proto.unsqueeze(0), p=2, dim=-1).squeeze(0)
            else:
                merged_proto = batch_proto

            self._dmc_grpo_domain_proto[sid] = merged_proto.detach().cpu()
            self._dmc_grpo_domain_seen[sid] = self._dmc_grpo_domain_seen.get(sid, 0) + int(sid_idx.numel())

        if not self._dmc_grpo_domain_proto:
            raise RuntimeError("DMC-GRPO failed to build domain prototypes.")

        proto_sids = sorted(self._dmc_grpo_domain_proto.keys())
        proto_mat = torch.stack([self._dmc_grpo_domain_proto[sid] for sid in proto_sids], dim=0).to(
            device=seq_repr_device, dtype=torch.float32
        )
        proto_mat = torch.nn.functional.normalize(proto_mat, p=2, dim=-1)
        sid_to_col = {sid: idx for idx, sid in enumerate(proto_sids)}

        own_col_list = [sid_to_col.get(int(sid), 0) for sid in source_id.detach().cpu().tolist()]
        own_cols = torch.as_tensor(own_col_list, device=seq_repr_device, dtype=torch.long)

        sim_to_proto = torch.matmul(seq_repr, proto_mat.transpose(0, 1))
        own_sim = sim_to_proto[torch.arange(num_samples, device=seq_repr_device), own_cols]
        num_domains = int(proto_mat.size(0))
        if num_domains > 1:
            other_sim_mean = (sim_to_proto.sum(dim=-1) - own_sim) / float(num_domains - 1)
        else:
            other_sim_mean = torch.zeros_like(own_sim)
        s_dom = own_sim - other_sim_mean

        transfer_density = 0.0
        if num_domains > 1:
            transfer_threshold = float(self.config.algorithm.get("dmc_grpo_transfer_threshold", 0.2))
            transfer_topk = int(self.config.algorithm.get("dmc_grpo_transfer_topk", 3))
            domain_temperature = max(float(self.config.algorithm.get("dmc_grpo_domain_temperature", 0.2)), 1e-6)

            proto_sim = torch.matmul(proto_mat, proto_mat.transpose(0, 1))
            transfer_mat = torch.relu(proto_sim - transfer_threshold)
            transfer_mat.fill_diagonal_(0.0)

            if transfer_topk > 0 and transfer_topk < num_domains:
                keep_k = min(transfer_topk, num_domains - 1)
                if keep_k > 0:
                    top_values, top_indices = torch.topk(transfer_mat, k=keep_k, dim=-1)
                    sparse_transfer = torch.zeros_like(transfer_mat)
                    sparse_transfer.scatter_(1, top_indices, top_values)
                    transfer_mat = sparse_transfer

            assign_prob = torch.softmax(sim_to_proto / domain_temperature, dim=-1)
            own_transfer = transfer_mat.index_select(0, own_cols)
            s_trans = (own_transfer * assign_prob).sum(dim=-1)
            transfer_density = float((transfer_mat > 0).to(dtype=torch.float32).mean().item())
        else:
            s_trans = torch.zeros_like(s_dom)

        eps = 1e-6
        component_zscore = bool(self.config.algorithm.get("dmc_grpo_component_zscore", True))

        def _standardize(x: torch.Tensor) -> torch.Tensor:
            x = x.to(dtype=torch.float32)
            return (x - x.mean()) / (x.std(unbiased=False) + eps)

        if component_zscore:
            s_prompt_use = _standardize(s_prompt)
            s_dom_use = _standardize(s_dom)
            s_trans_use = _standardize(s_trans)
        else:
            s_prompt_use = s_prompt
            s_dom_use = s_dom
            s_trans_use = s_trans

        alpha = float(self.config.algorithm.get("dmc_grpo_alpha", 1.0))
        beta = float(self.config.algorithm.get("dmc_grpo_beta", 1.0))
        gamma = float(self.config.algorithm.get("dmc_grpo_gamma", 1.0))
        eta = float(self.config.algorithm.get("dmc_grpo_eta", 0.5))
        score_clip = float(self.config.algorithm.get("dmc_grpo_score_clip", 5.0))
        scale_low = max(float(self.config.algorithm.get("dmc_grpo_scale_clip_low", 0.5)), eps)
        scale_high = max(float(self.config.algorithm.get("dmc_grpo_scale_clip_high", 1.5)), scale_low)

        dmc_score = alpha * s_prompt_use + beta * s_dom_use + gamma * s_trans_use
        dmc_score = torch.clamp(dmc_score, min=-score_clip, max=score_clip)
        dmc_scale = torch.exp(eta * dmc_score)
        dmc_scale = torch.clamp(dmc_scale, min=scale_low, max=scale_high)

        batch.batch["dmc_grpo_prompt_score"] = s_prompt.to(device=seq_repr_device, dtype=torch.float32)
        batch.batch["dmc_grpo_dom_score"] = s_dom.to(device=seq_repr_device, dtype=torch.float32)
        batch.batch["dmc_grpo_trans_score"] = s_trans.to(device=seq_repr_device, dtype=torch.float32)
        batch.batch["dmc_grpo_score"] = dmc_score.to(device=seq_repr_device, dtype=torch.float32)
        batch.batch["dmc_grpo_scale"] = dmc_scale.to(device=seq_repr_device, dtype=torch.float32)

        metrics["dmc_grpo/meta_repr_type_id"] = float({"embed": 0, "last_layer": 1, "log_prob": 2}.get(
            self._normalize_repr_type(repr_type), -1
        ))
        metrics["dmc_grpo/meta_num_samples"] = float(num_samples)
        metrics["dmc_grpo/num_prompts"] = float(num_prompts)
        metrics["dmc_grpo/num_domains_live"] = float(num_domains)
        metrics["dmc_grpo/domain_memory_size"] = float(len(self._dmc_grpo_domain_proto))
        metrics["dmc_grpo/positive_ratio"] = float(pos_mask.to(dtype=torch.float32).mean().item())
        metrics["dmc_grpo/prompt_positive_ratio"] = float(prompt_pos_total / max(num_samples, 1))

        metrics["dmc_grpo/prompt_score_mean"] = float(s_prompt.mean().item())
        metrics["dmc_grpo/dom_score_mean"] = float(s_dom.mean().item())
        metrics["dmc_grpo/trans_score_mean"] = float(s_trans.mean().item())
        metrics["dmc_grpo/score_mean"] = float(dmc_score.mean().item())
        metrics["dmc_grpo/score_std"] = float(dmc_score.std(unbiased=False).item())
        metrics["dmc_grpo/score_min"] = float(dmc_score.min().item())
        metrics["dmc_grpo/score_max"] = float(dmc_score.max().item())
        metrics["dmc_grpo/scale_mean"] = float(dmc_scale.mean().item())
        metrics["dmc_grpo/scale_std"] = float(dmc_scale.std(unbiased=False).item())
        metrics["dmc_grpo/scale_min"] = float(dmc_scale.min().item())
        metrics["dmc_grpo/scale_max"] = float(dmc_scale.max().item())
        metrics["dmc_grpo/own_proto_sim_mean"] = float(own_sim.mean().item())
        metrics["dmc_grpo/other_proto_sim_mean"] = float(other_sim_mean.mean().item())
        metrics["dmc_grpo/transfer_density"] = transfer_density

        if not self._dmc_grpo_hparams_logged:
            metrics["dmc_grpo/hparam_alpha"] = float(alpha)
            metrics["dmc_grpo/hparam_beta"] = float(beta)
            metrics["dmc_grpo/hparam_gamma"] = float(gamma)
            metrics["dmc_grpo/hparam_eta"] = float(eta)
            metrics["dmc_grpo/hparam_score_clip"] = float(score_clip)
            metrics["dmc_grpo/hparam_scale_clip_low"] = float(scale_low)
            metrics["dmc_grpo/hparam_scale_clip_high"] = float(scale_high)
            metrics["dmc_grpo/hparam_proto_momentum"] = float(proto_momentum)
            metrics["dmc_grpo/hparam_transfer_threshold"] = float(
                self.config.algorithm.get("dmc_grpo_transfer_threshold", 0.2)
            )
            metrics["dmc_grpo/hparam_transfer_topk"] = float(
                self.config.algorithm.get("dmc_grpo_transfer_topk", 3)
            )
            metrics["dmc_grpo/hparam_domain_temperature"] = float(
                self.config.algorithm.get("dmc_grpo_domain_temperature", 0.2)
            )
            metrics["dmc_grpo/hparam_component_zscore"] = float(component_zscore)
            print(
                "[DMC-GRPO] hparams: "
                f"repr={self.config.algorithm.get('dmc_grpo_repr_type', 'last_layer')} "
                f"alpha={alpha} beta={beta} gamma={gamma} eta={eta} "
                f"score_clip={score_clip} scale=[{scale_low},{scale_high}] "
                f"proto_momentum={proto_momentum} transfer_th={self.config.algorithm.get('dmc_grpo_transfer_threshold', 0.2)} "
                f"topk={self.config.algorithm.get('dmc_grpo_transfer_topk', 3)} "
                f"post_norm={bool(self.config.algorithm.get('dmc_grpo_post_norm', False))}",
                flush=True,
            )
            self._dmc_grpo_hparams_logged = True

    def _compute_dp_mcpo_meta_scores(self, batch: DataProto, metrics: dict[str, Any]) -> None:
        if not self.dp_mcpo_enable:
            return
        if self.dp_mcpo_bank is None:
            raise RuntimeError("DP-MCPO enabled but knowledge bank is not initialized")
        if "source_id" not in batch.batch:
            raise ValueError("DP-MCPO requires source_id in batch. Ensure data_source is provided by dataset.")

        repr_type = self.config.algorithm.get("dp_mcpo_repr_type", "log_prob")
        seq_repr = self._extract_train_sequence_repr(batch=batch, repr_type=repr_type)
        seq_repr_device = batch.batch["token_level_rewards"].device
        seq_repr = seq_repr.to(device=seq_repr_device, dtype=torch.float32)

        source_id = batch.batch["source_id"].to(device=seq_repr_device, dtype=torch.long)
        if source_id.size(0) != seq_repr.size(0):
            raise ValueError(
                f"DP-MCPO source_id and seq_repr size mismatch: {source_id.size(0)} vs {seq_repr.size(0)}"
            )

        dp_fit_scores, pc_scores, sd_scores, score_metrics = self.dp_mcpo_bank.update_and_score(
            seq_repr=seq_repr,
            source_id=source_id,
        )
        batch.batch["dp_mcpo_dp_fit_scores"] = dp_fit_scores.to(dtype=torch.float32, device=seq_repr_device)
        batch.batch["dp_mcpo_pc_scores"] = pc_scores.to(dtype=torch.float32, device=seq_repr_device)
        batch.batch["dp_mcpo_sd_scores"] = sd_scores.to(dtype=torch.float32, device=seq_repr_device)
        metrics.update(score_metrics)
        metrics["dp_mcpo/meta_repr_type_id"] = float({"embed": 0, "last_layer": 1, "log_prob": 2}.get(
            self._normalize_repr_type(repr_type), -1
        ))
        metrics["dp_mcpo/meta_num_samples"] = float(seq_repr.size(0))
        metrics["dp_mcpo/meta_num_features"] = float(seq_repr.size(1))
        metrics["dp_mcpo/num_clusters"] = float(score_metrics.get("trainer/dp_mcpo_num_clusters", 0.0))
        metrics["dp_mcpo/new_clusters"] = float(score_metrics.get("trainer/dp_mcpo_new_clusters", 0.0))
        metrics["dp_mcpo/dp_fit_mean"] = float(score_metrics.get("trainer/dp_mcpo_dp_fit_mean", 0.0))
        metrics["dp_mcpo/pc_mean"] = float(score_metrics.get("trainer/dp_mcpo_pc_mean", 0.0))
        metrics["dp_mcpo/sd_mean"] = float(score_metrics.get("trainer/dp_mcpo_sd_mean", 0.0))
        if self.dp_mcpo_bank is not None:
            metrics["dp_mcpo/bank_num_clusters_live"] = float(self.dp_mcpo_bank.num_clusters)

    def _ensure_dp_mcpo_pc_scores(
        self,
        batch: DataProto,
        metrics: dict[str, Any],
        timing_raw: Optional[dict[str, float]] = None,
        timer_name: str = "dp_mcpo_scores_repair",
    ) -> None:
        """Ensure dp_mcpo_pc policy loss always receives required DP-MCPO score tensors."""
        loss_mode = self.config.actor_rollout_ref.actor.policy_loss.get("loss_mode", "vanilla")
        if loss_mode != "dp_mcpo_pc":
            return

        required_keys = ("dp_mcpo_dp_fit_scores", "dp_mcpo_pc_scores", "dp_mcpo_sd_scores")
        missing = [k for k in required_keys if k not in batch.batch.keys()]
        if not missing:
            return

        cfg_adv_estimator = self.config.algorithm.get("adv_estimator", "")
        cfg_enable = self._is_dp_mcpo_adv_estimator_cfg(cfg_adv_estimator)
        if cfg_enable and not self.dp_mcpo_enable:
            # Runtime self-check: if init-time parsing missed enum/string variant, recover here.
            self.dp_mcpo_enable = True
            if self.dp_mcpo_bank is None:
                self.dp_mcpo_bank = self._build_dp_mcpo_bank()

        if not (self.dp_mcpo_enable or cfg_enable):
            raise ValueError(
                "loss_mode=dp_mcpo_pc requires algorithm.adv_estimator=dp_mcpo so DP-MCPO meta scores are computed. "
                f"Got adv_estimator={cfg_adv_estimator!r}. Missing keys: {missing}"
            )

        if timing_raw is not None:
            with marked_timer(timer_name, timing_raw, color="orange"):
                self._compute_dp_mcpo_meta_scores(batch=batch, metrics=metrics)
        else:
            self._compute_dp_mcpo_meta_scores(batch=batch, metrics=metrics)

        missing_after = [k for k in required_keys if k not in batch.batch.keys()]
        if missing_after:
            raise ValueError(
                "Failed to populate DP-MCPO score tensors for dp_mcpo_pc. "
                f"Missing keys after recompute: {missing_after}; available keys: {list(batch.batch.keys())}"
            )
        metrics["dp_mcpo/score_repair_triggered"] = 1.0

    @staticmethod
    def _safe_corrcoef(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> float:
        x = x.detach().to(dtype=torch.float32).reshape(-1)
        y = y.detach().to(dtype=torch.float32).reshape(-1)
        if x.numel() < 2 or y.numel() < 2 or x.numel() != y.numel():
            return 0.0
        x = x - x.mean()
        y = y - y.mean()
        denom = torch.sqrt((x.square().sum() + eps) * (y.square().sum() + eps))
        if not torch.isfinite(denom) or float(denom.item()) <= 0:
            return 0.0
        corr = (x * y).sum() / denom
        if not torch.isfinite(corr):
            return 0.0
        return float(corr.item())

    def _append_dp_mcpo_adv_metrics(self, batch: DataProto, metrics: dict[str, Any]) -> None:
        """Compute DP-MCPO gate diagnostics for per-step logging."""
        if not self.dp_mcpo_enable:
            return
        required = [
            "token_level_rewards",
            "response_mask",
            "advantages",
            "dp_mcpo_dp_fit_scores",
            "dp_mcpo_pc_scores",
            "dp_mcpo_sd_scores",
        ]
        if any(k not in batch.batch.keys() for k in required):
            return
        if "uid" not in batch.non_tensor_batch:
            return

        with torch.no_grad():
            reward_sum = batch.batch["token_level_rewards"].sum(dim=-1).to(torch.float32)
            response_mask = batch.batch["response_mask"].to(torch.float32)
            adv_seq = batch.batch["advantages"].sum(dim=-1).to(torch.float32) / response_mask.sum(dim=-1).clamp(min=1.0)
            group_idx = core_algos.as_torch_index(batch.non_tensor_batch["uid"], device=reward_sum.device)
            eps = 1e-6

            reward_mean_g, reward_std_g, _ = core_algos.group_mean_std(reward_sum, group_idx, eps=eps)
            if bool(self.config.algorithm.get("norm_adv_by_std_in_grpo", True)):
                grpo_adv = (reward_sum - reward_mean_g[group_idx]) / (reward_std_g[group_idx] + eps)
            else:
                grpo_adv = reward_sum - reward_mean_g[group_idx]

            def _zscore_group(x: torch.Tensor) -> torch.Tensor:
                x = x.to(dtype=torch.float32, device=reward_sum.device)
                mean_x, std_x, _ = core_algos.group_mean_std(x, group_idx, eps=eps)
                return (x - mean_x[group_idx]) / (std_x[group_idx] + eps)

            z_dp = _zscore_group(batch.batch["dp_mcpo_dp_fit_scores"])
            z_pc = _zscore_group(batch.batch["dp_mcpo_pc_scores"])
            z_sd = _zscore_group(batch.batch["dp_mcpo_sd_scores"])

            tau_dp = float(self.config.algorithm.get("dp_mcpo_tau_dp", 1.0))
            tau_pc = float(self.config.algorithm.get("dp_mcpo_tau_pc", 1.0))
            tau_sd = float(self.config.algorithm.get("dp_mcpo_tau_sd", 1.0))
            gate_eps = float(self.config.algorithm.get("dp_mcpo_gate_eps", 1e-8))
            beta = float(self.config.algorithm.get("dp_mcpo_beta", 1.0))
            exp_clip = float(self.config.algorithm.get("dp_mcpo_exp_clip", 5.0))

            g_dp = torch.sigmoid(tau_dp * z_dp)
            g_pc = torch.sigmoid(tau_pc * z_pc)
            g_sd = torch.sigmoid(tau_sd * z_sd)
            g_meta = (g_dp * g_pc * g_sd).clamp(min=gate_eps).pow(1.0 / 3.0)
            mean_meta, _, _ = core_algos.group_mean_std(g_meta, group_idx, eps=eps)
            centered_meta = g_meta - mean_meta[group_idx]
            log_scale = torch.clamp(beta * centered_meta, min=-exp_clip, max=exp_clip)
            scale = torch.exp(log_scale)
            raw_adv = grpo_adv * scale

            metrics["dp_mcpo/hparam_beta"] = float(beta)
            metrics["dp_mcpo/hparam_tau_dp"] = float(tau_dp)
            metrics["dp_mcpo/hparam_tau_pc"] = float(tau_pc)
            metrics["dp_mcpo/hparam_tau_sd"] = float(tau_sd)
            metrics["dp_mcpo/hparam_exp_clip"] = float(exp_clip)

            metrics["dp_mcpo/gate_dp_mean"] = float(g_dp.mean().item())
            metrics["dp_mcpo/gate_pc_mean"] = float(g_pc.mean().item())
            metrics["dp_mcpo/gate_sd_mean"] = float(g_sd.mean().item())
            metrics["dp_mcpo/gate_meta_mean"] = float(g_meta.mean().item())
            metrics["dp_mcpo/gate_meta_std"] = float(g_meta.std(unbiased=False).item())
            metrics["dp_mcpo/scale_mean"] = float(scale.mean().item())
            metrics["dp_mcpo/scale_std"] = float(scale.std(unbiased=False).item())
            metrics["dp_mcpo/log_scale_mean"] = float(log_scale.mean().item())
            metrics["dp_mcpo/log_scale_max"] = float(log_scale.max().item())
            metrics["dp_mcpo/log_scale_min"] = float(log_scale.min().item())
            metrics["dp_mcpo/grpo_adv_mean"] = float(grpo_adv.mean().item())
            metrics["dp_mcpo/grpo_adv_std"] = float(grpo_adv.std(unbiased=False).item())
            metrics["dp_mcpo/raw_adv_mean"] = float(raw_adv.mean().item())
            metrics["dp_mcpo/raw_adv_std"] = float(raw_adv.std(unbiased=False).item())
            metrics["dp_mcpo/final_adv_mean"] = float(adv_seq.mean().item())
            metrics["dp_mcpo/final_adv_std"] = float(adv_seq.std(unbiased=False).item())

            metrics["dp_mcpo/corr_zdp_zpc"] = self._safe_corrcoef(z_dp, z_pc)
            metrics["dp_mcpo/corr_zdp_zsd"] = self._safe_corrcoef(z_dp, z_sd)
            metrics["dp_mcpo/corr_zpc_zsd"] = self._safe_corrcoef(z_pc, z_sd)
            metrics["dp_mcpo/corr_gate_grpo"] = self._safe_corrcoef(g_meta, grpo_adv)
            metrics["dp_mcpo/corr_gate_final_adv"] = self._safe_corrcoef(g_meta, adv_seq)

            if not self._dp_mcpo_hparams_logged:
                print(
                    "[DP-MCPO] hparams: "
                    f"repr={self.config.algorithm.get('dp_mcpo_repr_type', 'log_prob')} "
                    f"beta={beta} tau=({tau_dp},{tau_pc},{tau_sd}) "
                    f"exp_clip={exp_clip} gate_eps={gate_eps} "
                    f"post_norm={bool(self.config.algorithm.get('dp_mcpo_post_norm', True))} "
                    f"bank_momentum={float(self.config.algorithm.get('dp_mcpo_bank_momentum', 0.9))} "
                    f"count_decay={float(self.config.algorithm.get('dp_mcpo_count_decay', 0.999))} "
                    f"min_var={float(self.config.algorithm.get('dp_mcpo_min_var', 1e-4))} "
                    f"sd_temp={float(self.config.algorithm.get('dp_mcpo_sd_temperature', 0.2))}"
                )
                self._dp_mcpo_hparams_logged = True

    def _append_dmc_grpo_adv_metrics(self, batch: DataProto, metrics: dict[str, Any]) -> None:
        """Append DMC-GRPO diagnostics to verify metacognitive scale impacts advantages."""
        if not self.dmc_grpo_enable:
            return
        required = ["token_level_rewards", "response_mask", "advantages", "dmc_grpo_score", "dmc_grpo_scale"]
        if any(k not in batch.batch.keys() for k in required):
            return
        if "uid" not in batch.non_tensor_batch:
            return

        with torch.no_grad():
            reward_sum = batch.batch["token_level_rewards"].sum(dim=-1).to(torch.float32)
            response_mask = batch.batch["response_mask"].to(torch.float32)
            adv_seq = batch.batch["advantages"].sum(dim=-1).to(torch.float32) / response_mask.sum(dim=-1).clamp(min=1.0)
            dmc_score = batch.batch["dmc_grpo_score"].to(dtype=torch.float32)
            dmc_scale = batch.batch["dmc_grpo_scale"].to(dtype=torch.float32)

            group_idx = core_algos.as_torch_index(batch.non_tensor_batch["uid"], device=reward_sum.device)
            eps = 1e-6
            reward_mean_g, reward_std_g, _ = core_algos.group_mean_std(reward_sum, group_idx, eps=eps)
            if bool(self.config.algorithm.get("norm_adv_by_std_in_grpo", True)):
                grpo_adv = (reward_sum - reward_mean_g[group_idx]) / (reward_std_g[group_idx] + eps)
            else:
                grpo_adv = reward_sum - reward_mean_g[group_idx]
            raw_adv = grpo_adv * dmc_scale

            metrics["dmc_grpo/grpo_adv_mean"] = float(grpo_adv.mean().item())
            metrics["dmc_grpo/grpo_adv_std"] = float(grpo_adv.std(unbiased=False).item())
            metrics["dmc_grpo/raw_adv_mean"] = float(raw_adv.mean().item())
            metrics["dmc_grpo/raw_adv_std"] = float(raw_adv.std(unbiased=False).item())
            metrics["dmc_grpo/final_adv_mean"] = float(adv_seq.mean().item())
            metrics["dmc_grpo/final_adv_std"] = float(adv_seq.std(unbiased=False).item())
            metrics["dmc_grpo/corr_score_grpo_adv"] = self._safe_corrcoef(dmc_score, grpo_adv)
            metrics["dmc_grpo/corr_scale_raw_adv"] = self._safe_corrcoef(dmc_scale, raw_adv)
            metrics["dmc_grpo/corr_scale_final_adv"] = self._safe_corrcoef(dmc_scale, adv_seq)
            metrics["dmc_grpo/corr_score_final_adv"] = self._safe_corrcoef(dmc_score, adv_seq)

    def _dump_val_repr(self, all_reprs: list, all_data_sources: list, suffix: str):
        X = np.concatenate([np.asarray(r) for r in all_reprs], axis=0)
        X = np.asarray(X, dtype=np.float32, order="C")
        if X.ndim != 2:
            X = X.reshape(X.shape[0], -1)

        labels = np.asarray(list(all_data_sources)[: X.shape[0]], dtype=object)
        if labels.shape[0] < X.shape[0]:
            pad = np.full((X.shape[0] - labels.shape[0],), "unknown", dtype=object)
            labels = np.concatenate([labels, pad], axis=0)

        out_dir = self.config.trainer.get("val_repr_dump_dir", None)
        if not out_dir:
            out_dir = os.path.join(self.config.trainer.get("default_local_dir", "."), "val_repr")
        os.makedirs(out_dir, exist_ok=True)

        dump_format = str(self.config.trainer.get("val_repr_dump_format", "npz")).lower()
        dump_format = {"npy+csv": "npy_csv", "npy_csv": "npy_csv"}.get(dump_format, dump_format)
        base_name = f"val_repr_step{self.global_steps}_{suffix}"
        payload = {
            "repr": X,
            "data_source": labels,
            "step": np.asarray([self.global_steps], dtype=np.int64),
            "repr_type": np.asarray([suffix], dtype=object),
        }
        tmp_suffix = f".tmp.{os.getpid()}"

        if dump_format == "npz":
            out_path = os.path.join(out_dir, f"{base_name}.npz")
            tmp_path = out_path + tmp_suffix
            with open(tmp_path, "wb") as f:
                np.savez_compressed(f, **payload)
            os.replace(tmp_path, out_path)
            print(f"Saved val representation dump to {out_path}")
            return

        if dump_format == "pt":
            out_path = os.path.join(out_dir, f"{base_name}.pt")
            tmp_path = out_path + tmp_suffix
            torch.save(payload, tmp_path)
            os.replace(tmp_path, out_path)
            print(f"Saved val representation dump to {out_path}")
            return

        if dump_format == "npy_csv":
            repr_path = os.path.join(out_dir, f"{base_name}.npy")
            meta_path = os.path.join(out_dir, f"{base_name}_meta.csv")
            repr_tmp = repr_path + tmp_suffix
            meta_tmp = meta_path + tmp_suffix
            with open(repr_tmp, "wb") as f:
                np.save(f, X)
            with open(meta_tmp, "w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["index", "data_source", "step", "repr_type"])
                for i in range(X.shape[0]):
                    writer.writerow([i, str(labels[i]), int(self.global_steps), suffix])
            os.replace(repr_tmp, repr_path)
            os.replace(meta_tmp, meta_path)
            print(f"Saved val representation dump to {repr_path}")
            print(f"Saved val representation metadata to {meta_path}")
            return

        if dump_format == "csv":
            out_path = os.path.join(out_dir, f"{base_name}.csv")
            tmp_path = out_path + tmp_suffix
            with open(tmp_path, "w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                header = ["index", "data_source", "step", "repr_type"] + [f"f{i}" for i in range(X.shape[1])]
                writer.writerow(header)
                for i in range(X.shape[0]):
                    writer.writerow([i, str(labels[i]), int(self.global_steps), suffix, *X[i].tolist()])
            os.replace(tmp_path, out_path)
            print(f"Saved val representation dump to {out_path}")
            return

        raise ValueError(
            f"Unsupported trainer.val_repr_dump_format={dump_format}. "
            "Use one of: npz, pt, npy_csv, csv."
        )

    def _plot_val_tsne(self, all_reprs: list, all_data_sources_tsne: list, suffix: str = "embed"):
        """Plot validation output distribution by data_source using t-SNE (2D).

        suffix: 'embed', 'last_layer', or 'log_prob'.
        """
        try:
            from sklearn.manifold import TSNE
        except ImportError:
            print("Warning: sklearn not available, skipping val t-SNE plot.")
            return
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("Warning: matplotlib not available, skipping val t-SNE plot.")
            return

        X = np.concatenate([np.asarray(r) for r in all_reprs], axis=0)
        X = np.asarray(X, dtype=np.float32, order="C")
        if X.ndim != 2:
            X = X.reshape(X.shape[0], -1)

        n_samples = X.shape[0]
        labels = list(all_data_sources_tsne)
        if len(labels) < n_samples:
            labels.extend(["unknown"] * (n_samples - len(labels)))
        elif len(labels) > n_samples:
            labels = labels[:n_samples]

        # Group close dataset variants into the same top-level category color.
        labels = [self._canonicalize_data_source_label(x) for x in labels]

        finite_mask = np.isfinite(X).all(axis=1)
        if not finite_mask.all():
            keep = np.nonzero(finite_mask)[0]
            X = X[keep]
            labels = [labels[i] for i in keep]
            n_samples = X.shape[0]
            if n_samples == 0:
                print("Warning: all t-SNE inputs are non-finite, cannot plot.")
                return

        max_per_source = self.config.trainer.get("val_tsne_max_per_source", 60)
        rng = np.random.default_rng(42)
        keep_idx = []
        for u in set(labels):
            idx = [i for i, l in enumerate(labels) if l == u]
            if len(idx) <= max_per_source:
                keep_idx.extend(idx)
            else:
                keep_idx.extend(rng.choice(idx, max_per_source, replace=False).tolist())
        keep_idx = np.asarray(keep_idx, dtype=np.int64)
        X = X[keep_idx]
        labels = [labels[i] for i in keep_idx]
        n_samples = X.shape[0]

        max_samp = self.config.trainer.get("val_tsne_max_samples", 2000)
        if n_samples > max_samp:
            idx = rng.choice(n_samples, max_samp, replace=False)
            X = X[idx]
            labels = [labels[i] for i in idx]
            n_samples = max_samp

        if n_samples == 0:
            print("Warning: empty t-SNE inputs after filtering, cannot plot.")
            return

        # t-SNE requires at least 2 samples. Duplicate one sample with tiny jitter if needed.
        if n_samples == 1:
            jitter = np.full_like(X[:1], 1e-4, dtype=np.float32)
            X = np.concatenate([X, X[:1] + jitter], axis=0)
            labels.append(labels[0] if labels else "unknown")
            n_samples = 2
            print("Warning: only 1 sample for t-SNE; duplicated one sample with tiny jitter.")

        # Degenerate representations (common when fallback vectors dominate) are valid,
        # but numerical jitter improves t-SNE stability.
        probe_n = min(n_samples, 512)
        uniq_probe = np.unique(X[:probe_n], axis=0).shape[0]
        if uniq_probe <= 2 or float(np.std(X)) < 1e-8:
            scale = max(float(np.std(X)), 1.0)
            noise = rng.normal(loc=0.0, scale=1e-4 * scale, size=X.shape).astype(np.float32)
            X = X + noise
            print(
                "Warning: val t-SNE inputs are highly degenerate; added tiny jitter "
                f"before {suffix} plotting."
            )

        method = str(self.config.trainer.get("val_tsne_method", "exact"))
        if method not in {"exact", "barnes_hut"}:
            method = "exact"
        # Prefer exact by default to avoid barnes-hut C-extension instability.
        if bool(self.config.trainer.get("val_tsne_force_exact", True)):
            method = "exact"

        if method == "exact":
            exact_max_samples = int(self.config.trainer.get("val_tsne_exact_max_samples", 1200))
            if n_samples > exact_max_samples:
                idx = rng.choice(n_samples, exact_max_samples, replace=False)
                X = X[idx]
                labels = [labels[i] for i in idx]
                n_samples = exact_max_samples

        perplexity = min(30, max(2, n_samples // 4))
        perplexity = min(perplexity, max(1, n_samples - 1))

        tsne_kwargs = {
            "n_components": 2,
            "random_state": 42,
            "perplexity": perplexity,
            "init": "pca",
            "learning_rate": "auto",
            "method": method,
        }
        try:
            import inspect

            sig = inspect.signature(TSNE)
            if "n_jobs" in sig.parameters:
                tsne_kwargs["n_jobs"] = 1
        except Exception:
            pass

        X2 = None
        try:
            tsne = TSNE(**tsne_kwargs)
            X2 = tsne.fit_transform(X)
        except Exception as e:
            print(f"Warning: val t-SNE ({suffix}) first attempt failed, retrying with safer params: {e}")
            try:
                retry_kwargs = dict(tsne_kwargs)
                retry_kwargs["method"] = "exact"
                retry_kwargs["init"] = "random"
                retry_kwargs["perplexity"] = min(5, max(1, n_samples - 1))
                tsne = TSNE(**retry_kwargs)
                X2 = tsne.fit_transform(X)
            except Exception as e_retry:
                print(
                    f"Warning: val t-SNE ({suffix}) retry failed ({e_retry}); "
                    "using 2D fallback projection for plotting."
                )
                X_center = X - X.mean(axis=0, keepdims=True)
                if X_center.shape[1] >= 2:
                    X2 = X_center[:, :2]
                else:
                    X2 = np.pad(X_center, ((0, 0), (0, 2 - X_center.shape[1])), mode="constant")

        unique_labels = sorted(set(labels))
        class_stats = self._compute_tsne_class_stats(X2, labels, unique_labels)
        n_labels = max(len(unique_labels), 1)
        if n_labels <= 10:
            colors = plt.cm.tab10(np.linspace(0, 1, n_labels))
        elif n_labels <= 20:
            colors = plt.cm.tab20(np.linspace(0, 1, n_labels))
        else:
            colors = plt.cm.nipy_spectral(np.linspace(0, 1, n_labels))
        label2color = {u: colors[i] for i, u in enumerate(unique_labels)}

        fig, ax = plt.subplots(figsize=(11.5, 8.0))
        for u in unique_labels:
            mask = np.asarray([l == u for l in labels], dtype=bool)
            c = label2color[u]
            ax.scatter(
                X2[mask, 0], X2[mask, 1],
                s=18,
                alpha=0.80,
                c=[c],
                edgecolors=[c],
                linewidths=0.35,
                marker="o",
                label=u,
                rasterized=True,
            )
            st = class_stats.get(u, {})
            cx, cy = st.get("centroid_x"), st.get("centroid_y")
            if cx is not None and cy is not None and np.isfinite(cx) and np.isfinite(cy):
                ax.scatter(
                    [cx],
                    [cy],
                    s=70,
                    c=[c],
                    edgecolors="black",
                    linewidths=0.9,
                    marker="X",
                    zorder=5,
                    rasterized=True,
                )
                if bool(self.config.trainer.get("val_tsne_label_centroids", False)):
                    ax.annotate(
                        f"{u}\nn={int(st.get('n', 0))}",
                        xy=(cx, cy),
                        xytext=(4, 4),
                        textcoords="offset points",
                        fontsize=7,
                        color="black",
                        bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": c, "alpha": 0.72},
                    )
        ax.set_title(f"Validation t-SNE by category (step {self.global_steps}, {suffix})", fontsize=14)
        ax.set_xlabel("t-SNE-1", fontsize=11)
        ax.set_ylabel("t-SNE-2", fontsize=11)
        ax.tick_params(axis="both", which="both", labelsize=9, direction="out", length=3.5, width=0.8)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.8)
            spine.set_color("black")
        ax.set_aspect("equal", adjustable="box")
        legend = ax.legend(
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
            borderaxespad=0.0,
            frameon=False,
            fontsize=10,
            title="Category",
            title_fontsize=11,
            markerscale=1.2,
            handletextpad=0.4,
            labelspacing=0.5,
        )
        if legend is not None:
            legend._legend_box.align = "left"
        if bool(self.config.trainer.get("val_tsne_show_class_stats", False)):
            summary_lines = []
            for u in unique_labels:
                st = class_stats.get(u, {})
                n = int(st.get("n", 0))
                disp = st.get("dispersion_rms", float("nan"))
                sep = st.get("nearest_centroid_dist", float("nan"))
                ov = st.get("overlap_ratio", float("nan"))
                summary_lines.append(f"{u:8s} n={n:4d}  disp={disp:6.3f}  sep={sep:6.3f}  ov={ov:6.3f}")
            if summary_lines:
                ax.text(
                    1.01,
                    0.02,
                    "\n".join(summary_lines),
                    transform=ax.transAxes,
                    va="bottom",
                    ha="left",
                    fontsize=8,
                    family="monospace",
                    bbox={"boxstyle": "round,pad=0.28", "fc": "white", "ec": "gray", "alpha": 0.86},
                )
            fig.subplots_adjust(right=0.70)
        else:
            fig.subplots_adjust(right=0.78)
        out_dir = self.config.trainer.get("default_local_dir", ".")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"val_tsne_step{self.global_steps}_{suffix}.png")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved val t-SNE plot to {out_path}")

        if bool(self.config.trainer.get("val_tsne_dump_class_stats", True)) and class_stats:
            stats_path = os.path.join(out_dir, f"val_tsne_step{self.global_steps}_{suffix}_class_stats.csv")
            with open(stats_path, "w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        "label",
                        "n",
                        "centroid_x",
                        "centroid_y",
                        "dispersion_rms",
                        "dispersion_p90",
                        "std_x",
                        "std_y",
                        "anisotropy",
                        "nearest_centroid_dist",
                        "overlap_ratio",
                    ]
                )
                for u in unique_labels:
                    st = class_stats.get(u, {})
                    writer.writerow(
                        [
                            u,
                            int(st.get("n", 0)),
                            float(st.get("centroid_x", np.nan)),
                            float(st.get("centroid_y", np.nan)),
                            float(st.get("dispersion_rms", np.nan)),
                            float(st.get("dispersion_p90", np.nan)),
                            float(st.get("std_x", np.nan)),
                            float(st.get("std_y", np.nan)),
                            float(st.get("anisotropy", np.nan)),
                            float(st.get("nearest_centroid_dist", np.nan)),
                            float(st.get("overlap_ratio", np.nan)),
                        ]
                    )
            print(f"Saved val t-SNE class stats to {stats_path}")

    def _compute_tsne_class_stats(self, X2: np.ndarray, labels: list[str], unique_labels: list[str]) -> dict[str, dict]:
        """Compute per-class compactness/separation stats in 2D t-SNE space."""
        stats: dict[str, dict] = {}
        centroids: dict[str, np.ndarray] = {}

        for u in unique_labels:
            mask = np.asarray([l == u for l in labels], dtype=bool)
            pts = X2[mask]
            n = int(pts.shape[0])
            if n == 0:
                stats[u] = {
                    "n": 0,
                    "centroid_x": np.nan,
                    "centroid_y": np.nan,
                    "dispersion_rms": np.nan,
                    "dispersion_p90": np.nan,
                    "std_x": np.nan,
                    "std_y": np.nan,
                    "anisotropy": np.nan,
                    "nearest_centroid_dist": np.nan,
                    "overlap_ratio": np.nan,
                }
                continue

            centroid = np.mean(pts, axis=0)
            centroids[u] = centroid
            d = np.linalg.norm(pts - centroid[None, :], axis=1)
            std_xy = np.std(pts, axis=0)
            std_x = float(std_xy[0]) if std_xy.shape[0] > 0 else float("nan")
            std_y = float(std_xy[1]) if std_xy.shape[0] > 1 else float("nan")
            lo = min(std_x, std_y) if np.isfinite(std_x) and np.isfinite(std_y) else float("nan")
            hi = max(std_x, std_y) if np.isfinite(std_x) and np.isfinite(std_y) else float("nan")
            anisotropy = float((hi + 1e-8) / (lo + 1e-8)) if np.isfinite(lo) and np.isfinite(hi) else float("nan")

            stats[u] = {
                "n": n,
                "centroid_x": float(centroid[0]),
                "centroid_y": float(centroid[1]),
                "dispersion_rms": float(np.sqrt(np.mean(d**2))) if d.size > 0 else float("nan"),
                "dispersion_p90": float(np.percentile(d, 90)) if d.size > 0 else float("nan"),
                "std_x": std_x,
                "std_y": std_y,
                "anisotropy": anisotropy,
                "nearest_centroid_dist": float("nan"),
                "overlap_ratio": float("nan"),
            }

        # Separation: nearest centroid distance; overlap ratio = p90_radius / nearest_distance.
        for u in unique_labels:
            cu = centroids.get(u)
            if cu is None:
                continue
            dists = []
            for v in unique_labels:
                if v == u:
                    continue
                cv = centroids.get(v)
                if cv is None:
                    continue
                dists.append(float(np.linalg.norm(cu - cv)))
            if dists:
                nearest = float(min(dists))
                stats[u]["nearest_centroid_dist"] = nearest
                p90 = float(stats[u].get("dispersion_p90", np.nan))
                if np.isfinite(p90) and nearest > 1e-12:
                    stats[u]["overlap_ratio"] = float(p90 / nearest)
        return stats

    def _canonicalize_data_source_label(self, label: str) -> str:
        raw = str(label).strip().lower()
        norm = re.sub(r"[^a-z0-9]+", "_", raw).strip("_")
        if not norm:
            return "unknown"

        if norm in {"math", "aime24", "aime25", "gsm8k", "gsm", "amc", "math500"}:
            return "math"
        if norm in {"code", "lcb_v5", "lcb_v6", "lcb", "livecodebench", "mbpp", "humaneval"}:
            return "code"
        if norm in {"safety", "saferlhf", "safe_rlhf", "safe"}:
            return "safety"
        if norm in {"science", "stem"}:
            return "science"
        if norm in {"tooluse", "tool_use", "tools", "tool"}:
            return "tooluse"

        if any(tok in norm for tok in ("aime", "math", "gsm", "amc")):
            return "math"
        if any(tok in norm for tok in ("lcb", "code", "humaneval", "mbpp", "apps", "leetcode")):
            return "code"
        if any(tok in norm for tok in ("safe", "safety", "saferlhf", "harmless", "hh")):
            return "safety"
        if any(tok in norm for tok in ("science", "bio", "chem", "phys")):
            return "science"
        if any(tok in norm for tok in ("tool", "function_call", "functioncall", "agent")):
            return "tooluse"
        return norm

    def _sanitize_metric_component(self, x: str) -> str:
        key = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(x).strip())
        key = key.strip("_")
        return key or "unknown"

    def _extract_eval_group_labels(self, test_batch: DataProto, n_rows: int) -> np.ndarray:
        """Build eval metric grouping labels.

        Keep t-SNE grouping unchanged (still data_source), but for validation metrics we split
        selected sources by benchmark/split from extra_info:
        - science: SciKnowEval vs SciBench
        - tooluse: TooluseTest vs TooluseVal
        """
        ds_raw = test_batch.non_tensor_batch.get("data_source", ["unknown"] * n_rows)
        ds_arr = np.atleast_1d(ds_raw).astype(object)
        if ds_arr.shape[0] < n_rows:
            pad = np.full((n_rows - ds_arr.shape[0],), "unknown", dtype=object)
            ds_arr = np.concatenate([ds_arr, pad], axis=0)
        elif ds_arr.shape[0] > n_rows:
            ds_arr = ds_arr[:n_rows]

        extra_raw = test_batch.non_tensor_batch.get("extra_info", None)
        if extra_raw is None:
            return ds_arr
        extra_arr = np.atleast_1d(extra_raw).astype(object)
        if extra_arr.shape[0] < n_rows:
            pad = np.full((n_rows - extra_arr.shape[0],), None, dtype=object)
            extra_arr = np.concatenate([extra_arr, pad], axis=0)
        elif extra_arr.shape[0] > n_rows:
            extra_arr = extra_arr[:n_rows]

        labels = ds_arr.copy()
        for i in range(n_rows):
            base = str(ds_arr[i]).strip()
            ex = extra_arr[i]
            ex_obj: dict[str, Any] = {}
            if isinstance(ex, dict):
                ex_obj = ex
            elif isinstance(ex, str):
                s = ex.strip()
                if s:
                    try:
                        parsed = json.loads(s)
                        if isinstance(parsed, dict):
                            ex_obj = parsed
                    except Exception:
                        ex_obj = {}

            if base.lower() == "science":
                bench = str(ex_obj.get("benchmark", "")).strip()
                if bench in {"SciKnowEval", "SciBench", "GPQA"}:
                    labels[i] = bench
            elif base.lower() == "tooluse":
                split = str(ex_obj.get("split", "")).strip()
                if split in {"TooluseTest", "TooluseVal"}:
                    labels[i] = split

        return labels

    def _spectral_metrics(self, X: np.ndarray) -> tuple[float, float]:
        if X.ndim != 2 or X.shape[0] < 2:
            return float("nan"), float("nan")
        X_center = X - X.mean(axis=0, keepdims=True)
        if not np.isfinite(X_center).all():
            return float("nan"), float("nan")
        singular_values = np.linalg.svd(X_center, full_matrices=False, compute_uv=False)
        eigvals = (singular_values ** 2) / max(X.shape[0] - 1, 1)
        eigvals = eigvals[eigvals > 1e-12]
        if eigvals.size == 0:
            return 0.0, 0.0
        total = float(eigvals.sum())
        pr = (total * total) / float(np.square(eigvals).sum())
        probs = eigvals / total
        erank = float(np.exp(-(probs * np.log(probs + 1e-12)).sum()))
        return float(pr), erank

    def _centroid_distance_metrics(self, X: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
        unique = sorted({str(x) for x in labels.tolist()})
        if len(unique) < 2:
            return float("nan"), float("nan")
        centroids = []
        for label in unique:
            mask = np.asarray([str(x) == label for x in labels.tolist()], dtype=bool)
            subset = X[mask]
            if subset.shape[0] == 0:
                continue
            centroids.append(subset.mean(axis=0))
        if len(centroids) < 2:
            return float("nan"), float("nan")
        centroids_arr = np.stack(centroids, axis=0)
        dists = np.linalg.norm(centroids_arr[:, None, :] - centroids_arr[None, :, :], axis=-1)
        iu = np.triu_indices_from(dists, k=1)
        pairwise = dists[iu]
        return float(pairwise.mean()), float(pairwise.min())

    def _compute_knn_id_metrics(
        self,
        X: np.ndarray,
        labels: np.ndarray,
        k: int,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        n_samples = X.shape[0]
        nan_vec = np.full((n_samples,), np.nan, dtype=np.float32)
        if n_samples <= 1:
            return nan_vec, nan_vec, float("nan")

        try:
            from sklearn.metrics import silhouette_score
            from sklearn.neighbors import NearestNeighbors
        except ImportError:
            if not getattr(self, "_warned_val_id_missing_sklearn", False):
                print(
                    "Warning: val_id_metrics=True but sklearn is missing; "
                    "LID/purity/silhouette will be NaN (PR/eRank still computed)."
                )
                self._warned_val_id_missing_sklearn = True
            return nan_vec, nan_vec, float("nan")

        k_eff = max(1, min(int(k), n_samples - 1))
        nbrs = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean")
        nbrs.fit(X)
        distances, indices = nbrs.kneighbors(X)
        distances = distances[:, 1:]
        indices = indices[:, 1:]

        r_max = np.maximum(distances[:, -1], 1e-12)
        ratios = np.maximum(distances, 1e-12) / r_max[:, None]
        lid = -1.0 / np.mean(np.log(ratios + 1e-12), axis=1)

        neigh_labels = labels[indices]
        purity = np.mean(neigh_labels == labels[:, None], axis=1)

        unique_labels, counts = np.unique(labels, return_counts=True)
        if unique_labels.size < 2 or np.any(counts < 2):
            silhouette = float("nan")
        else:
            mapping = {label: i for i, label in enumerate(unique_labels.tolist())}
            encoded = np.asarray([mapping[x] for x in labels.tolist()], dtype=np.int64)
            try:
                silhouette = float(silhouette_score(X, encoded, metric="euclidean"))
            except Exception:
                silhouette = float("nan")
        return lid.astype(np.float32), purity.astype(np.float32), silhouette

    def _safe_nanmean(self, x: np.ndarray) -> float:
        if x.size == 0:
            return float("nan")
        if not np.isfinite(x).any():
            return float("nan")
        return float(np.nanmean(x))

    def _safe_nanmedian(self, x: np.ndarray) -> float:
        if x.size == 0:
            return float("nan")
        if not np.isfinite(x).any():
            return float("nan")
        return float(np.nanmedian(x))

    def _compute_val_id_metrics(self, all_reprs: list, all_data_sources: list, suffix: str) -> dict[str, float]:
        X = np.concatenate([np.asarray(r) for r in all_reprs], axis=0)
        X = np.asarray(X, dtype=np.float32, order="C")
        if X.ndim != 2:
            X = X.reshape(X.shape[0], -1)

        labels = np.asarray(list(all_data_sources)[: X.shape[0]], dtype=object)
        if labels.shape[0] < X.shape[0]:
            pad = np.full((X.shape[0] - labels.shape[0],), "unknown", dtype=object)
            labels = np.concatenate([labels, pad], axis=0)

        finite_mask = np.isfinite(X).all(axis=1)
        X = X[finite_mask]
        labels = labels[finite_mask]
        labels = np.asarray([str(x) for x in labels.tolist()], dtype=object)
        if bool(self.config.trainer.get("val_id_group_sources", True)):
            labels = np.asarray([self._canonicalize_data_source_label(x) for x in labels.tolist()], dtype=object)
        if X.shape[0] == 0:
            return {}

        max_samples = int(self.config.trainer.get("val_id_max_samples", 5000))
        if X.shape[0] > max_samples:
            rng = np.random.default_rng(42)
            idx = rng.choice(X.shape[0], size=max_samples, replace=False)
            X = X[idx]
            labels = labels[idx]

        pr_global, erank_global = self._spectral_metrics(X)
        centroid_mean_dist, centroid_min_dist = self._centroid_distance_metrics(X, labels)
        lid, purity, silhouette = self._compute_knn_id_metrics(
            X=X,
            labels=labels,
            k=int(self.config.trainer.get("val_id_k", 10)),
        )

        prefix = f"val-id/{suffix}"
        out: dict[str, float] = {
            f"{prefix}/n_samples": float(X.shape[0]),
            f"{prefix}/n_features": float(X.shape[1]),
            f"{prefix}/n_sources": float(len(set(labels.tolist()))),
            f"{prefix}/lid_mean": self._safe_nanmean(lid),
            f"{prefix}/lid_median": self._safe_nanmedian(lid),
            f"{prefix}/purity_mean": self._safe_nanmean(purity),
            f"{prefix}/purity_median": self._safe_nanmedian(purity),
            f"{prefix}/pr_global": float(pr_global),
            f"{prefix}/erank_global": float(erank_global),
            f"{prefix}/silhouette": float(silhouette),
            f"{prefix}/centroid_mean_dist": float(centroid_mean_dist),
            f"{prefix}/centroid_min_dist": float(centroid_min_dist),
        }

        if bool(self.config.trainer.get("val_id_per_source", True)):
            for source in sorted(set(labels.tolist())):
                mask = np.asarray([x == source for x in labels.tolist()], dtype=bool)
                X_src = X[mask]
                lid_src = lid[mask]
                purity_src = purity[mask]
                pr_src, erank_src = self._spectral_metrics(X_src)
                src_key = self._sanitize_metric_component(source)
                src_prefix = f"{prefix}/source/{src_key}"
                out[f"{src_prefix}/n_samples"] = float(X_src.shape[0])
                out[f"{src_prefix}/lid_mean"] = self._safe_nanmean(lid_src)
                out[f"{src_prefix}/lid_median"] = self._safe_nanmedian(lid_src)
                out[f"{src_prefix}/purity_mean"] = self._safe_nanmean(purity_src)
                out[f"{src_prefix}/purity_median"] = self._safe_nanmedian(purity_src)
                out[f"{src_prefix}/pr"] = float(pr_src)
                out[f"{src_prefix}/erank"] = float(erank_src)

        print(
            f"[val-id] step={self.global_steps} repr={suffix} "
            f"n={X.shape[0]} D={X.shape[1]} "
            f"lid_mean={out[f'{prefix}/lid_mean']:.4f} "
            f"pr={out[f'{prefix}/pr_global']:.4f} "
            f"erank={out[f'{prefix}/erank_global']:.4f}"
        )
        return out

    def _validate(self):
        data_source_lst = []
        reward_extra_infos_dict: dict[str, list] = defaultdict(list)
        # For val representation diagnostics: collect sequence reprs and data_source per sample.
        val_repr_types = self._get_val_repr_types()
        all_reprs_by_type: dict[str, list] = {repr_type: [] for repr_type in val_repr_types}
        all_data_sources_by_type: dict[str, list] = {repr_type: [] for repr_type in val_repr_types}
        val_tsne_enabled = bool(self.config.trainer.get("val_tsne_plot", False))
        val_repr_dump_enabled = bool(self.config.trainer.get("val_repr_dump", False))
        val_id_enabled = bool(self.config.trainer.get("val_id_metrics", False))
        if val_tsne_enabled:
            missing_deps = []
            try:
                from sklearn.manifold import TSNE as _TSNE  # noqa: F401
            except ImportError:
                missing_deps.append("sklearn")
            try:
                import matplotlib as _matplotlib  # noqa: F401
            except ImportError:
                missing_deps.append("matplotlib")
            if missing_deps:
                val_tsne_enabled = False
                if not getattr(self, "_warned_val_tsne_missing_deps", False):
                    print(
                        "Warning: val_tsne_plot=True but missing dependencies "
                        f"({', '.join(missing_deps)}); skipping val t-SNE collection."
                    )
                    self._warned_val_tsne_missing_deps = True

        # Lists to collect samples for the table
        sample_inputs = []
        sample_outputs = []
        sample_gts = []
        sample_scores = []
        sample_turns = []
        sample_uids = []

        for test_data in self.val_dataloader:
            test_batch = DataProto.from_single_dict(test_data)

            if "uid" not in test_batch.non_tensor_batch:
                test_batch.non_tensor_batch["uid"] = np.array(
                    [str(uuid.uuid4()) for _ in range(len(test_batch.batch))], dtype=object
                )

            # repeat test batch
            repeat_times = int(self.config.actor_rollout_ref.rollout.val_kwargs.n)
            n_by_data_source_cfg = self.config.actor_rollout_ref.rollout.val_kwargs.get("n_by_data_source", None)
            ds_raw = test_batch.non_tensor_batch.get("data_source", None)
            if n_by_data_source_cfg and ds_raw is not None:
                # Optional per-data_source override for validation repeats.
                # Example: {AIME24: 32, AIME25: 32} with default val_kwargs.n for others.
                ds_arr = np.asarray(ds_raw, dtype=object).reshape(-1)
                n_by_data_source = {str(k): int(v) for k, v in dict(n_by_data_source_cfg).items()}
                repeat_vec = np.asarray([n_by_data_source.get(str(ds), repeat_times) for ds in ds_arr], dtype=np.int64)
                if repeat_vec.size > 0 and not np.all(repeat_vec == repeat_times):
                    idx = np.repeat(np.arange(repeat_vec.size, dtype=np.int64), repeat_vec)
                    idx_t = torch.as_tensor(idx, device=test_batch.batch.device)
                    test_batch.reorder(idx_t)
                else:
                    test_batch = test_batch.repeat(repeat_times=repeat_times, interleave=True)
            else:
                test_batch = test_batch.repeat(repeat_times=repeat_times, interleave=True)
            
            # After repeat, ensure all non_tensor_batch fields have correct length
            # This is critical because some fields might not be properly repeated
            expected_batch_size = test_batch.batch.batch_size[0]
            for key, val in test_batch.non_tensor_batch.items():
                if isinstance(val, np.ndarray) and val.shape[0] != expected_batch_size:
                    print(f"Warning: Fixing non_tensor_batch field '{key}' after repeat: length={val.shape[0]}, expected={expected_batch_size}")
                    if val.shape[0] < expected_batch_size:
                        # Field is shorter than expected, pad with last value
                        padding = np.repeat(val[-1:], expected_batch_size - val.shape[0], axis=0)
                        test_batch.non_tensor_batch[key] = np.concatenate([val, padding], axis=0)
                    else:
                        # Field is longer than expected, trim it
                        test_batch.non_tensor_batch[key] = val[:expected_batch_size]

            # we only do validation on rule-based rm
            if self.config.reward_model.enable and test_batch[0].non_tensor_batch["reward_model"]["style"] == "model":
                return {}

            ground_truths = [
                item.non_tensor_batch.get("reward_model", {}).get("ground_truth", None) for item in test_batch
            ]
            sample_gts.extend(ground_truths)

            test_gen_batch = self._get_gen_batch(test_batch)
            assert test_gen_batch.batch is not None, "test_gen_batch.batch should not be None after _get_gen_batch()"
            
            # After _get_gen_batch, verify consistency again (especially for async_rollout_mode)
            # Note: test_gen_batch.batch is already checked to be not None above
            if self.async_rollout_mode:
                # In async_rollout_mode, _get_gen_batch updates non_tensor_batch from original batch
                # We need to ensure all fields have correct length
                expected_gen_batch_size = test_gen_batch.batch.batch_size[0]
                for key, val in test_gen_batch.non_tensor_batch.items():
                    if isinstance(val, np.ndarray) and val.shape[0] != expected_gen_batch_size:
                        print(f"Warning: Fixing non_tensor_batch field '{key}' after _get_gen_batch: length={val.shape[0]}, expected={expected_gen_batch_size}")
                        if val.shape[0] < expected_gen_batch_size:
                            # Pad with last value
                            padding = np.repeat(val[-1:], expected_gen_batch_size - val.shape[0], axis=0)
                            test_gen_batch.non_tensor_batch[key] = np.concatenate([val, padding], axis=0)
                        else:
                            # Trim to match batch size
                            test_gen_batch.non_tensor_batch[key] = val[:expected_gen_batch_size]
            test_gen_batch.meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": self.config.actor_rollout_ref.rollout.val_kwargs.do_sample,
                "validate": True,
                "global_steps": self.global_steps,
            }
            print(f"test_gen_batch meta info: {test_gen_batch.meta_info}")

            # Before padding, ensure all non_tensor_batch fields are consistent
            # This prevents errors in concat during padding
            # Note: test_gen_batch.batch is already checked to be not None above
            expected_gen_batch_size = test_gen_batch.batch.batch_size[0]
            for key, val in test_gen_batch.non_tensor_batch.items():
                if isinstance(val, np.ndarray) and val.shape[0] != expected_gen_batch_size:
                    print(f"Warning: Fixing non_tensor_batch field '{key}' before padding: length={val.shape[0]}, expected={expected_gen_batch_size}")
                    if val.shape[0] < expected_gen_batch_size:
                        # Pad with last value
                        padding = np.repeat(val[-1:], expected_gen_batch_size - val.shape[0], axis=0)
                        test_gen_batch.non_tensor_batch[key] = np.concatenate([val, padding], axis=0)
                    else:
                        # Trim to match batch size
                        test_gen_batch.non_tensor_batch[key] = val[:expected_gen_batch_size]
            
            # pad to be divisible by dp_size
            size_divisor = (
                self.actor_rollout_wg.world_size
                if not self.async_rollout_mode
                else self.config.actor_rollout_ref.rollout.agent.num_workers
            )
            test_gen_batch_padded, pad_size = pad_dataproto_to_divisor(test_gen_batch, size_divisor)
            if not self.async_rollout_mode:
                test_output_gen_batch_padded = self.actor_rollout_wg.generate_sequences(test_gen_batch_padded)
            else:
                test_output_gen_batch_padded = self.async_rollout_manager.generate_sequences(test_gen_batch_padded)

            # unpad
            test_output_gen_batch = unpad_dataproto(test_output_gen_batch_padded, pad_size=pad_size)

            print("validation generation end")

            # Store generated outputs
            output_ids = test_output_gen_batch.batch["responses"]
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            sample_outputs.extend(output_texts)

            # Before union, ensure test_batch's non_tensor_batch fields are correctly repeated
            # This is a workaround for cases where some fields might not be properly repeated
            # Check if batch sizes match
            test_batch_size = test_batch.batch.batch_size[0]
            test_output_batch_size = test_output_gen_batch.batch.batch_size[0]
            
            if test_batch_size != test_output_batch_size:
                # If sizes don't match, we need to adjust test_batch's non_tensor_batch
                # This can happen if padding/unpadding changed the batch size
                print(f"Warning: Batch size mismatch: test_batch={test_batch_size}, test_output={test_output_batch_size}")
                # Trim or pad test_batch to match test_output_gen_batch
                if test_batch_size > test_output_batch_size:
                    # Trim test_batch
                    indices = torch.arange(test_output_batch_size, device=test_batch.batch.device)
                    test_batch = test_batch.reorder(indices)
                elif test_batch_size < test_output_batch_size:
                    # This shouldn't happen, but if it does, we need to repeat
                    remaining = test_output_batch_size - test_batch_size
                    # Repeat the last few items
                    last_indices = torch.arange(test_batch_size - remaining, test_batch_size, device=test_batch.batch.device)
                    additional_batch = test_batch.reorder(last_indices)
                    test_batch = DataProto.concat([test_batch, additional_batch])
            
            # Verify non_tensor_batch consistency before union
            for key in test_batch.non_tensor_batch.keys():
                if key in test_output_gen_batch.non_tensor_batch:
                    # Skip if already in test_output_gen_batch (will be handled by union)
                    continue
                val = test_batch.non_tensor_batch[key]
                if isinstance(val, np.ndarray) and val.shape[0] != test_batch.batch.batch_size[0]:
                    # Fix inconsistent non_tensor_batch field
                    print(f"Warning: Fixing inconsistent non_tensor_batch field '{key}': length={val.shape[0]}, batch_size={test_batch.batch.batch_size[0]}")
                    # Field length doesn't match expected, use pad/trim fallback.
                    if val.shape[0] < test_batch.batch.batch_size[0]:
                        padding = np.repeat(val[-1:], test_batch.batch.batch_size[0] - val.shape[0], axis=0)
                        test_batch.non_tensor_batch[key] = np.concatenate([val, padding], axis=0)
                    else:
                        # Trim to match batch size
                        test_batch.non_tensor_batch[key] = val[:test_batch.batch.batch_size[0]]
            
            # Avoid union assert: generation output may include ground_truth etc. from reward_extra_info
            # (e.g. safetybench) with different layout/None padding. Prefer test_batch's meta.
            meta_keys = {"ground_truth", "data_source", "reward_model", "uid"}
            for k in list(test_output_gen_batch.non_tensor_batch.keys()):
                if k in meta_keys and k in test_batch.non_tensor_batch:
                    del test_output_gen_batch.non_tensor_batch[k]
            
            test_batch = test_batch.union(test_output_gen_batch)
            test_batch.meta_info["validate"] = True

            # Optional: collect validation representations (embed / last_layer / log_prob)
            # for t-SNE and/or offline ID analysis by data_source.
            if val_tsne_enabled or val_repr_dump_enabled or val_id_enabled:
                if "response_mask" not in test_batch.batch:
                    test_batch.batch["response_mask"] = compute_response_mask(test_batch)
                orig_len = test_batch.batch.batch_size[0]
                size_divisor = (
                    self.actor_rollout_wg.world_size
                    if not self.async_rollout_mode
                    else self.config.actor_rollout_ref.rollout.agent.num_workers
                )
                test_batch_padded, pad_size_tsne = pad_dataproto_to_divisor(test_batch, size_divisor)
                ds = test_batch.non_tensor_batch.get("data_source", None)

                def extract_ds(n: int) -> list[str]:
                    labels: list[str] = []
                    if ds is not None:
                        d = np.atleast_1d(ds)
                        for i in range(min(n, d.shape[0])):
                            labels.append(str(d.flat[i]))
                        if d.shape[0] < n:
                            labels.extend(["unknown"] * (n - d.shape[0]))
                    else:
                        labels.extend(["unknown"] * n)
                    return labels

                try:
                    micro = self.config.actor_rollout_ref.rollout.get("log_prob_micro_batch_size_per_gpu") or self.config.actor_rollout_ref.ref.get("log_prob_micro_batch_size_per_gpu", 8)
                    test_batch_padded.meta_info = getattr(test_batch_padded, "meta_info", {}) or {}
                    test_batch_padded.meta_info["micro_batch_size"] = micro
                except Exception as e:
                    print(f"Warning: val representation setup failed for this batch: {e}")
                    test_batch_padded = None

                if test_batch_padded is not None:
                    batch_labels = extract_ds(orig_len)
                    for repr_type in val_repr_types:
                        try:
                            seq_repr = self._extract_val_sequence_repr(test_batch_padded, repr_type=repr_type)
                            if pad_size_tsne > 0:
                                seq_repr = seq_repr[:orig_len]
                            all_reprs_by_type[repr_type].append(seq_repr)
                            all_data_sources_by_type[repr_type].extend(batch_labels)
                        except Exception as e:
                            print(f"Warning: val repr ({repr_type}) collection failed for this batch: {e}")

            # Store original inputs
            input_ids = test_batch.batch["prompts"]
            # TODO: Can we keep special tokens except for padding tokens?
            input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
            sample_inputs.extend(input_texts)
            sample_uids.extend(test_batch.non_tensor_batch["uid"])

            # evaluate using reward_function
            result = self._compute_or_extract_reward(test_batch, reward_fn=self.val_reward_fn, return_dict=True)
            reward_tensor = result["reward_tensor"]
            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)

            reward_extra_infos_dict["reward"].extend(scores)
            reward_extra_info = result.get("reward_extra_info", {})
            
            # Update test_batch.non_tensor_batch with reward_extra_info
            # This ensures that reward_extra_info fields (like 'options') are properly stored
            # and have the correct length matching the batch size
            if reward_extra_info:
                for key, values in reward_extra_info.items():
                    # Convert to numpy array if needed
                    if isinstance(values, list):
                        values = np.array(values, dtype=object)
                    elif not isinstance(values, np.ndarray):
                        values = np.array([values], dtype=object)
                    
                    # Ensure length matches batch size
                    if values.shape[0] != test_batch.batch.batch_size[0]:
                        print(f"Warning: reward_extra_info['{key}'] length {values.shape[0]} != batch_size {test_batch.batch.batch_size[0]}, fixing...")
                        if values.shape[0] < test_batch.batch.batch_size[0]:
                            # Pad with last value
                            padding = np.repeat(values[-1:], test_batch.batch.batch_size[0] - values.shape[0], axis=0)
                            values = np.concatenate([values, padding], axis=0)
                        else:
                            # Trim to match batch size
                            values = values[:test_batch.batch.batch_size[0]]
                    
                    # Store in non_tensor_batch
                    test_batch.non_tensor_batch[key] = values
                    
                    # Also add to reward_extra_infos_dict for logging
                    if key not in reward_extra_infos_dict:
                        reward_extra_infos_dict[key] = []
                    if isinstance(values, np.ndarray):
                        reward_extra_infos_dict[key].extend(values.tolist())
                    else:
                        reward_extra_infos_dict[key].extend(values if isinstance(values, list) else [values])

            # collect num_turns of each prompt
            if "__num_turns__" in test_batch.non_tensor_batch:
                sample_turns.append(test_batch.non_tensor_batch["__num_turns__"])

            # Metric grouping can be finer than data_source (e.g. SciKnowEval/SciBench, TooluseTest/TooluseVal).
            data_source_lst.append(self._extract_eval_group_labels(test_batch, int(reward_tensor.shape[0])))

        self._maybe_log_val_generations(inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores)

        if val_repr_dump_enabled:
            for repr_type in val_repr_types:
                if all_reprs_by_type[repr_type]:
                    self._dump_val_repr(
                        all_reprs_by_type[repr_type],
                        all_data_sources_by_type[repr_type],
                        suffix=repr_type,
                    )

        if val_tsne_enabled:
            for repr_type in val_repr_types:
                if all_reprs_by_type[repr_type]:
                    self._plot_val_tsne(
                        all_reprs_by_type[repr_type],
                        all_data_sources_by_type[repr_type],
                        suffix=repr_type,
                    )

        val_id_metric_dict: dict[str, float] = {}
        if val_id_enabled:
            for repr_type in val_repr_types:
                if all_reprs_by_type[repr_type]:
                    try:
                        val_id_metric_dict.update(
                            self._compute_val_id_metrics(
                                all_reprs=all_reprs_by_type[repr_type],
                                all_data_sources=all_data_sources_by_type[repr_type],
                                suffix=repr_type,
                            )
                        )
                    except Exception as e:
                        print(f"Warning: val ID metric computation failed for {repr_type}: {e}")

        # dump generations
        val_data_dir = self.config.trainer.get("validation_data_dir", None)
        if val_data_dir:
            self._dump_generations(
                inputs=sample_inputs,
                outputs=sample_outputs,
                gts=sample_gts,
                scores=sample_scores,
                reward_extra_infos_dict=reward_extra_infos_dict,
                dump_path=val_data_dir,
            )

        for key_info, lst in reward_extra_infos_dict.items():
            assert len(lst) == 0 or len(lst) == len(sample_scores), f"{key_info}: {len(lst)=}, {len(sample_scores)=}"

        if len(data_source_lst) == 0:
            # This can happen if val loop exits early or no valid batches were processed.
            # Return empty metrics instead of crashing.
            return {}

        data_sources = np.concatenate(data_source_lst, axis=0)

        data_src2var2metric2val = process_validation_metrics(data_sources, sample_uids, reward_extra_infos_dict)
        metric_dict = {}
        for data_source, var2metric2val in data_src2var2metric2val.items():
            core_var = "acc" if "acc" in var2metric2val else "reward"
            for var_name, metric2val in var2metric2val.items():
                n_max = max([int(name.split("@")[-1].split("/")[0]) for name in metric2val.keys()])
                for metric_name, metric_val in metric2val.items():
                    if (
                        (var_name == core_var)
                        and any(metric_name.startswith(pfx) for pfx in ["mean", "maj", "best"])
                        and (f"@{n_max}" in metric_name)
                    ):
                        metric_sec = "val-core"
                    else:
                        metric_sec = "val-aux"
                    pfx = f"{metric_sec}/{data_source}/{var_name}/{metric_name}"
                    metric_dict[pfx] = metric_val

        if len(sample_turns) > 0:
            sample_turns = np.concatenate(sample_turns)
            metric_dict["val-aux/num_turns/min"] = sample_turns.min()
            metric_dict["val-aux/num_turns/max"] = sample_turns.max()
            metric_dict["val-aux/num_turns/mean"] = sample_turns.mean()

        metric_dict.update(val_id_metric_dict)

        return metric_dict

    def init_workers(self):
        """Initialize distributed training workers using Ray backend.

        Creates:
        1. Ray resource pools from configuration
        2. Worker groups for each role (actor, critic, etc.)
        """
        self.resource_pool_manager.create_resource_pool()

        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # create actor and rollout
        actor_role = Role.ActorRolloutRef if Role.ActorRolloutRef in self.role_worker_mapping else Role.ActorRollout
        if self.hybrid_engine:
            resource_pool = self.resource_pool_manager.get_resource_pool(actor_role)
            actor_rollout_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[actor_role],
                config=self.config.actor_rollout_ref,
                role=str(actor_role),
            )
            self.resource_pool_to_cls[resource_pool][str(actor_role)] = actor_rollout_cls
        else:
            raise NotImplementedError

        # create critic
        if self.use_critic:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)

            from verl.workers.config import CriticConfig

            critic_cfg: CriticConfig = omega_conf_to_dataclass(self.config.critic)

            if self.use_legacy_worker_impl == "disable":
                # convert critic_cfg into TrainingWorkerConfig
                from verl.workers.engine_workers import TrainingWorkerConfig

                orig_critic_cfg = critic_cfg
                if orig_critic_cfg.strategy == "fsdp":
                    engine_config: FSDPEngineConfig = orig_critic_cfg.model.fsdp_config
                    engine_config.infer_max_token_len_per_gpu = critic_cfg.ppo_infer_max_token_len_per_gpu
                    engine_config.max_token_len_per_gpu = critic_cfg.ppo_max_token_len_per_gpu
                else:
                    raise NotImplementedError(f"Unknown strategy {orig_critic_cfg.strategy=}")

                critic_cfg = TrainingWorkerConfig(
                    model_type="value_model",
                    model_config=orig_critic_cfg.model_config,
                    engine_config=engine_config,
                    optimizer_config=orig_critic_cfg.optim,
                    checkpoint_config=orig_critic_cfg.checkpoint,
                )

            critic_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.Critic], config=critic_cfg)
            self.resource_pool_to_cls[resource_pool][str(Role.Critic)] = critic_cls

        # create reference policy if needed
        if self.use_reference_policy and Role.RefPolicy in self.role_worker_mapping:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(
                self.role_worker_mapping[Role.RefPolicy],
                config=self.config.actor_rollout_ref,
                role=str(Role.RefPolicy),
            )
            self.resource_pool_to_cls[resource_pool][str(Role.RefPolicy)] = ref_policy_cls

        # create a reward model if reward_fn is None
        # for legacy discriminative reward model, we create a reward model worker here
        # for reward loop discriminative reward model, we create a reward loop manager here
        if not self.use_reward_loop:
            # legacy reward model only handle reward-model based scenario
            if self.use_rm:
                # we create a RM here
                resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel)
                rm_cls = RayClassWithInitArgs(
                    self.role_worker_mapping[Role.RewardModel], config=self.config.reward_model
                )
                self.resource_pool_to_cls[resource_pool][str(Role.RewardModel)] = rm_cls
        else:
            # reward loop handle hybrid reward scenario (rule, disrm, genrm, ...)
            # Note: mode is always "async" since sync mode is deprecated
            can_reward_loop_parallelize = not self.use_rm or self.config.reward_model.enable_resource_pool
            # judge if we can asynchronously parallelize reward model with actor rollout
            # two condition that we can parallelize reward model with actor rollout:
            # 1. reward model is not enabled (rule-based reward can parallelize)
            # 2. reward model is enabled but extra resource pool is enabled
            # If we cannot parallelize, we should enable synchronous mode here, and launch a reward loop manager here
            # else for parallelize mode, we launch a reward worker for each rollout worker (in agent loop, not here)
            if not can_reward_loop_parallelize:
                from verl.experimental.reward_loop import RewardLoopManager

                self.config.reward_model.n_gpus_per_node = self.config.trainer.n_gpus_per_node
                resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel)
                self.reward_loop_manager = RewardLoopManager(
                    config=self.config,
                    rm_resource_pool=resource_pool,
                )

        # initialize WorkerGroup
        # NOTE: if you want to use a different resource pool for each role, which can support different parallel size,
        # you should not use `create_colocated_worker_cls`.
        # Instead, directly pass different resource pool to different worker groups.
        # See https://github.com/volcengine/verl/blob/master/examples/ray/tutorial.ipynb for more information.
        all_wg = {}
        wg_kwargs = {}  # Setting up kwargs for RayWorkerGroup
        if OmegaConf.select(self.config.trainer, "ray_wait_register_center_timeout") is not None:
            wg_kwargs["ray_wait_register_center_timeout"] = self.config.trainer.ray_wait_register_center_timeout
        if OmegaConf.select(self.config.global_profiler, "steps") is not None:
            wg_kwargs["profile_steps"] = OmegaConf.select(self.config.global_profiler, "steps")
            # Only require nsight worker options when tool is nsys
            if OmegaConf.select(self.config.global_profiler, "tool") == "nsys":
                assert (
                    OmegaConf.select(self.config.global_profiler.global_tool_config.nsys, "worker_nsight_options")
                    is not None
                ), "worker_nsight_options must be set when using nsys with profile_steps"
                wg_kwargs["worker_nsight_options"] = OmegaConf.to_container(
                    OmegaConf.select(self.config.global_profiler.global_tool_config.nsys, "worker_nsight_options")
                )
        wg_kwargs["device_name"] = self.device_name

        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(
                resource_pool=resource_pool,
                ray_cls_with_init=worker_dict_cls,
                **wg_kwargs,
            )
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)

        if self.use_critic:
            self.critic_wg = all_wg[str(Role.Critic)]
            if self.use_legacy_worker_impl == "disable":
                self.critic_wg.reset()
                # assign critic loss
                from functools import partial

                from verl.workers.utils.losses import value_loss

                value_loss_ = partial(value_loss, config=orig_critic_cfg)
                self.critic_wg.set_loss_fn(value_loss_)
            else:
                self.critic_wg.init_model()

        if self.use_reference_policy and not self.ref_in_actor:
            if str(Role.RefPolicy) in all_wg:
                self.ref_policy_wg = all_wg[str(Role.RefPolicy)]
                self.ref_policy_wg.init_model()
            else:
                # Model engine: ActorRolloutRefWorker
                assert str(Role.ActorRolloutRef) in all_wg, f"{all_wg.keys()=}"
                self.ref_policy_wg = all_wg[str(Role.ActorRolloutRef)]

        self.rm_wg = None
        # initalization of rm_wg will be deprecated in the future
        if self.use_rm and not self.use_reward_loop:
            self.rm_wg = all_wg[str(Role.RewardModel)]
            self.rm_wg.init_model()

        # we should create rollout at the end so that vllm can have a better estimation of kv cache memory
        self.actor_rollout_wg = all_wg[str(actor_role)]
        self.actor_rollout_wg.init_model()

        if self.ref_in_actor:
            self.ref_policy_wg = self.actor_rollout_wg

        # create async rollout manager and request scheduler
        # Note: mode is always "async" since sync mode is deprecated
        self.async_rollout_mode = True

        # Support custom AgentLoopManager via config
        manager_class_fqn = self.config.actor_rollout_ref.rollout.get("agent", {}).get("agent_loop_manager_class")
        if manager_class_fqn:
            AgentLoopManager = load_class_from_fqn(manager_class_fqn, "AgentLoopManager")
        else:
            from verl.experimental.agent_loop import AgentLoopManager

        if self.config.reward_model.enable and self.config.reward_model.enable_resource_pool:
            rm_resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel)
        else:
            rm_resource_pool = None

        self.async_rollout_manager = AgentLoopManager(
            config=self.config,
            worker_group=self.actor_rollout_wg,
            rm_resource_pool=rm_resource_pool,
        )

    def _save_checkpoint(self):
        from verl.utils.fs import local_mkdir_safe

        # path: given_path + `/global_step_{global_steps}` + `/actor`
        local_global_step_folder = os.path.join(
            self.config.trainer.default_local_dir, f"global_step_{self.global_steps}"
        )

        print(f"local_global_step_folder: {local_global_step_folder}")
        actor_local_path = os.path.join(local_global_step_folder, "actor")

        actor_remote_path = (
            None
            if self.config.trainer.default_hdfs_dir is None
            else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "actor")
        )

        remove_previous_ckpt_in_save = self.config.trainer.get("remove_previous_ckpt_in_save", False)
        if remove_previous_ckpt_in_save:
            print(
                "Warning: remove_previous_ckpt_in_save is deprecated,"
                + " set max_actor_ckpt_to_keep=1 and max_critic_ckpt_to_keep=1 instead"
            )
        max_actor_ckpt_to_keep = (
            self.config.trainer.get("max_actor_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )
        max_critic_ckpt_to_keep = (
            self.config.trainer.get("max_critic_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )

        self.actor_rollout_wg.save_checkpoint(
            actor_local_path, actor_remote_path, self.global_steps, max_ckpt_to_keep=max_actor_ckpt_to_keep
        )

        if self.use_critic:
            critic_local_path = os.path.join(local_global_step_folder, str(Role.Critic))
            critic_remote_path = (
                None
                if self.config.trainer.default_hdfs_dir is None
                else os.path.join(
                    self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", str(Role.Critic)
                )
            )
            self.critic_wg.save_checkpoint(
                critic_local_path, critic_remote_path, self.global_steps, max_ckpt_to_keep=max_critic_ckpt_to_keep
            )

        # save dataloader
        local_mkdir_safe(local_global_step_folder)
        dataloader_local_path = os.path.join(local_global_step_folder, "data.pt")
        dataloader_state_dict = self.train_dataloader.state_dict()
        torch.save(dataloader_state_dict, dataloader_local_path)

        # latest checkpointed iteration tracker (for atomic usage)
        if (
            hasattr(self.config.actor_rollout_ref.actor.checkpoint, "async_save")
            and self.config.actor_rollout_ref.actor.checkpoint.async_save
        ) or (
            "async_save" in self.config.actor_rollout_ref.actor.checkpoint
            and self.config.actor_rollout_ref.actor.checkpoint["async_save"]
        ):
            print("skip write latest_checkpointed_iteration.txt when async_save is True")
            return
        local_latest_checkpointed_iteration = os.path.join(
            self.config.trainer.default_local_dir, "latest_checkpointed_iteration.txt"
        )
        with open(local_latest_checkpointed_iteration, "w") as f:
            f.write(str(self.global_steps))

    def _load_checkpoint(self):
        if self.config.trainer.resume_mode == "disable":
            return 0

        # load from hdfs
        if self.config.trainer.default_hdfs_dir is not None:
            raise NotImplementedError("load from hdfs is not implemented yet")
        else:
            checkpoint_folder = self.config.trainer.default_local_dir  # TODO: check path
            if not os.path.isabs(checkpoint_folder):
                working_dir = os.getcwd()
                checkpoint_folder = os.path.join(working_dir, checkpoint_folder)
            global_step_folder = find_latest_ckpt_path(checkpoint_folder)  # None if no latest

        # find global_step_folder
        if self.config.trainer.resume_mode == "auto":
            if global_step_folder is None:
                print("Training from scratch")
                return 0
        else:
            if self.config.trainer.resume_mode == "resume_path":
                assert isinstance(self.config.trainer.resume_from_path, str), "resume ckpt must be str type"
                assert "global_step_" in self.config.trainer.resume_from_path, (
                    "resume ckpt must specify the global_steps"
                )
                global_step_folder = self.config.trainer.resume_from_path
                if not os.path.isabs(global_step_folder):
                    working_dir = os.getcwd()
                    global_step_folder = os.path.join(working_dir, global_step_folder)
        print(f"Load from checkpoint folder: {global_step_folder}")
        # set global step
        self.global_steps = int(global_step_folder.split("global_step_")[-1])

        print(f"Setting global step to {self.global_steps}")
        print(f"Resuming from {global_step_folder}")

        actor_path = os.path.join(global_step_folder, "actor")
        critic_path = os.path.join(global_step_folder, str(Role.Critic))
        # load actor
        self.actor_rollout_wg.load_checkpoint(
            actor_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load
        )
        # load critic
        if self.use_critic:
            self.critic_wg.load_checkpoint(
                critic_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load
            )

        # load dataloader,
        # TODO: from remote not implemented yet
        dataloader_local_path = os.path.join(global_step_folder, "data.pt")
        if os.path.exists(dataloader_local_path):
            dataloader_state_dict = torch.load(dataloader_local_path, weights_only=False)
            self.train_dataloader.load_state_dict(dataloader_state_dict)
        else:
            print(f"Warning: No dataloader state found at {dataloader_local_path}, will start from scratch")

    def _start_profiling(self, do_profile: bool) -> None:
        """Start profiling for all worker groups if profiling is enabled."""
        if do_profile:
            self.actor_rollout_wg.start_profile(role="e2e", profile_step=self.global_steps)
            if self.use_reference_policy:
                self.ref_policy_wg.start_profile(profile_step=self.global_steps)
            if self.use_critic:
                self.critic_wg.start_profile(profile_step=self.global_steps)
            if self.use_rm and not self.use_reward_loop:
                self.rm_wg.start_profile(profile_step=self.global_steps)

    def _stop_profiling(self, do_profile: bool) -> None:
        """Stop profiling for all worker groups if profiling is enabled."""
        if do_profile:
            self.actor_rollout_wg.stop_profile()
            if self.use_reference_policy:
                self.ref_policy_wg.stop_profile()
            if self.use_critic:
                self.critic_wg.stop_profile()
            if self.use_rm and not self.use_reward_loop:
                self.rm_wg.stop_profile()

    def _get_dp_size(self, worker_group, role: str) -> int:
        """Get data parallel size from worker group dispatch info.

        This method retrieves the data parallel size by querying the dispatch info
        for the specified role. The dispatch info is cached for subsequent calls.

        Args:
            worker_group: The worker group to query dispatch info from.
            role: The role name (e.g., "actor", "critic") to get DP size for.

        Returns:
            The data parallel size (number of DP ranks).
        """
        if role not in worker_group._dispatch_info:
            dp_rank_mapping = worker_group._query_dispatch_info(role)
            worker_group._dispatch_info[role] = dp_rank_mapping
        else:
            dp_rank_mapping = worker_group._dispatch_info[role]
        return max(dp_rank_mapping) + 1

    def _balance_batch(self, batch: DataProto, metrics, logging_prefix="global_seqlen", keep_minibatch=False):
        """Reorder the data on single controller such that each dp rank gets similar total tokens"""
        attention_mask = batch.batch["attention_mask"]
        batch_size = attention_mask.shape[0]
        global_seqlen_lst = batch.batch["attention_mask"].view(batch_size, -1).sum(-1)  # (train_batch_size,)
        workload_lst = calculate_workload(global_seqlen_lst)
        # Get dp_size from dispatch info to correctly balance across data parallel ranks
        # Note: world_size may include tensor/pipeline parallel dimensions, but we only want DP
        dp_size = self._get_dp_size(self.actor_rollout_wg, "actor")
        if keep_minibatch:
            # Decouple the DP balancing and mini-batching.
            minibatch_size = self.config.actor_rollout_ref.actor.get("ppo_mini_batch_size")
            minibatch_num = len(workload_lst) // minibatch_size
            global_partition_lst = [[] for _ in range(dp_size)]
            for i in range(minibatch_num):
                rearrange_minibatch_lst = get_seqlen_balanced_partitions(
                    workload_lst[i * minibatch_size : (i + 1) * minibatch_size],
                    k_partitions=dp_size,
                    equal_size=True,
                )
                for j, part in enumerate(rearrange_minibatch_lst):
                    global_partition_lst[j].extend([x + minibatch_size * i for x in part])
        else:
            global_partition_lst = get_seqlen_balanced_partitions(workload_lst, k_partitions=dp_size, equal_size=True)
        # Place smaller micro-batches at both ends to reduce the bubbles in pipeline parallel.
        for idx, partition in enumerate(global_partition_lst):
            partition.sort(key=lambda x: (workload_lst[x], x))
            ordered_partition = partition[::2] + partition[1::2][::-1]
            global_partition_lst[idx] = ordered_partition
        # reorder based on index. The data will be automatically equally partitioned by dispatch function
        global_idx = torch.tensor([j for partition in global_partition_lst for j in partition])
        batch.reorder(global_idx)
        global_balance_stats = log_seqlen_unbalance(
            seqlen_list=global_seqlen_lst, partitions=global_partition_lst, prefix=logging_prefix
        )
        metrics.update(global_balance_stats)

    def _compute_values(self, batch: DataProto) -> DataProto:
        if self.use_legacy_worker_impl == "disable":
            batch_td = batch.to_tensordict()
            # step 2: convert from padding to nopadding
            batch_td = left_right_2_no_padding(batch_td)
            # step 3: add meta info
            tu.assign_non_tensor(batch_td, compute_loss=False)
            output = self.critic_wg.infer_batch(batch_td)
            output = output.get()
            values = tu.get(output, "values")
            values = no_padding_2_padding(values, batch_td)
            values = tu.get_tensordict({"values": values.float()})
            values = DataProto.from_tensordict(values)
        else:
            values = self.critic_wg.compute_values(batch)
        return values

    def _compute_ref_log_prob(self, batch: DataProto) -> DataProto:
        if self.use_legacy_worker_impl == "disable":
            # step 1: convert dataproto to tensordict.
            batch_td = batch.to_tensordict()
            # step 2: convert from padding to nopadding
            batch_td = left_right_2_no_padding(batch_td)
            # step 3: add meta info
            tu.assign_non_tensor(batch_td, calculate_entropy=False, compute_loss=False)
            output = self.ref_policy_wg.compute_ref_log_prob(batch_td)
            # gather output
            log_probs = tu.get(output, "log_probs")
            # step 4. No padding to padding
            log_probs = no_padding_2_padding(log_probs, batch_td)
            # step 5: rebuild a tensordict and convert to dataproto
            ref_log_prob = tu.get_tensordict({"ref_log_prob": log_probs.float()})
            ref_log_prob = DataProto.from_tensordict(ref_log_prob)
        else:
            ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)

        return ref_log_prob

    def _compute_old_log_prob(self, batch: DataProto):
        if self.use_legacy_worker_impl == "disable":
            # TODO: remove step 1, 2, 4 after we make the whole training tensordict and padding free
            # step 1: convert dataproto to tensordict.
            batch_td = batch.to_tensordict()
            # step 2: convert from padding to nopadding
            batch_td = left_right_2_no_padding(batch_td)
            # step 3: add meta info
            tu.assign_non_tensor(batch_td, calculate_entropy=True, compute_loss=False)
            output = self.actor_rollout_wg.compute_log_prob(batch_td)
            # gather output
            entropy = tu.get(output, "entropy")
            log_probs = tu.get(output, "log_probs")
            old_log_prob_mfu = tu.get(output, "metrics")["mfu"]
            # step 4. No padding to padding
            entropy = no_padding_2_padding(entropy, batch_td)
            log_probs = no_padding_2_padding(log_probs, batch_td)
            # step 5: rebuild a tensordict and convert to dataproto
            old_log_prob = tu.get_tensordict({"old_log_probs": log_probs.float(), "entropys": entropy.float()})
            old_log_prob = DataProto.from_tensordict(old_log_prob)
        else:
            old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
            old_log_prob_mfu = 0
        return old_log_prob, old_log_prob_mfu

    def _update_actor(self, batch: DataProto) -> DataProto:
        rollout_config = self.config.actor_rollout_ref.rollout
        batch.meta_info["multi_turn"] = rollout_config.multi_turn.enable
        batch.meta_info["global_steps"] = self.global_steps
        # TODO: Make "temperature" single source of truth from generation.
        batch.meta_info["temperature"] = rollout_config.temperature
        prefill_control = self.config.actor_rollout_ref.actor.policy_loss.get("gradient_mcpo_prefill_control_path")
        if prefill_control:
            try:
                with open(prefill_control) as stream:
                    batch.meta_info["mcpo_prefill_responses"] = int(stream.read().strip())
            except FileNotFoundError:
                pass
        # update actor
        if self.use_legacy_worker_impl == "disable":
            batch_td = batch.to_tensordict()
            # step 2: convert from padding to no-padding
            batch_td = left_right_2_no_padding(batch_td)
            calculate_entropy = self.config.actor_rollout_ref.actor.entropy_coeff != 0.0
            ppo_mini_batch_size = self.config.actor_rollout_ref.actor.ppo_mini_batch_size
            ppo_mini_batch_size = ppo_mini_batch_size * self.config.actor_rollout_ref.rollout.n
            ppo_epochs = self.config.actor_rollout_ref.actor.ppo_epochs
            seed = self.config.actor_rollout_ref.actor.data_loader_seed
            shuffle = self.config.actor_rollout_ref.actor.shuffle
            tu.assign_non_tensor(
                batch_td,
                calculate_entropy=calculate_entropy,
                global_batch_size=ppo_mini_batch_size,
                mini_batch_size=ppo_mini_batch_size,
                epochs=ppo_epochs,
                seed=seed,
                dataloader_kwargs={"shuffle": shuffle},
            )

            actor_output = self.actor_rollout_wg.update_actor(batch_td)
            actor_output = tu.get(actor_output, "metrics")
            actor_output = rename_dict(actor_output, "actor/")
            # modify key name
            actor_output["perf/mfu/actor"] = actor_output.pop("actor/mfu")
            actor_output = DataProto.from_single_dict(data={}, meta_info={"metrics": actor_output})
        else:
            actor_output = self.actor_rollout_wg.update_actor(batch)
        return actor_output
 
    @staticmethod
    def _accumulate_timing(timing_raw: dict[str, float], total_key: str, phase_key: str) -> None:
        if phase_key in timing_raw:
            timing_raw[total_key] = timing_raw.get(total_key, 0.0) + timing_raw[phase_key]

    @staticmethod
    def _to_scalar_metric(value: Any, default: float = float("nan")) -> float:
        if value is None:
            return default
        if isinstance(value, (float, int, np.floating, np.integer)):
            return float(value)
        if isinstance(value, np.ndarray):
            if value.size == 0:
                return default
            return float(np.asarray(value, dtype=np.float32).mean())
        if isinstance(value, torch.Tensor):
            if value.numel() == 0:
                return default
            return float(value.detach().float().mean().item())
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _reduce_worker_metrics(output: DataProto | list[DataProto] | None) -> dict[str, Any]:
        """Normalize worker-group outputs so trainer can consume single-worker and multi-worker returns."""
        if output is None:
            return {}
        if isinstance(output, list):
            if len(output) == 0:
                return {}
            output = DataProto.concat(output)

        metrics = output.meta_info.get("metrics", {})
        if not metrics:
            return {}
        return reduce_metrics(dict(metrics))

    @staticmethod
    def _merge_reward_extra_infos(dst: dict[str, list], src: dict[str, list]) -> None:
        for key, values in src.items():
            if isinstance(values, np.ndarray):
                items = values.tolist()
            elif isinstance(values, list):
                items = values
            else:
                items = [values]
            dst.setdefault(key, []).extend(items)

    def _tag_mcpo_phase(self, batch: DataProto, phase: str) -> None:
        batch.non_tensor_batch["mcpo_phase"] = np.asarray([phase] * len(batch), dtype=object)
        if "uid" in batch.non_tensor_batch:
            batch.non_tensor_batch["uid"] = np.asarray(
                [f"{uid}__{phase}" for uid in batch.non_tensor_batch["uid"]],
                dtype=object,
            )
        device = batch.batch["input_ids"].device if batch.batch is not None and "input_ids" in batch.batch.keys() else None
        batch.batch["mcpo_is_support"] = torch.full((len(batch),), phase == "support", dtype=torch.bool, device=device)

    def _mcpo_split_support_query_masks(self, batch: DataProto) -> tuple[np.ndarray, np.ndarray]:
        """Split one logical mini-batch into source-wise support/query subsets once."""
        batch_size = len(batch)
        support_mask = np.zeros((batch_size,), dtype=bool)
        query_mask = np.zeros((batch_size,), dtype=bool)
        if batch_size == 0:
            return support_mask, query_mask

        if batch.batch is not None and "source_id" in batch.batch.keys():
            source_values = batch.batch["source_id"].detach().cpu().numpy()
        elif "data_source" in batch.non_tensor_batch:
            source_values = np.asarray(batch.non_tensor_batch["data_source"])
        else:
            source_values = np.zeros((batch_size,), dtype=np.int64)

        support_ratio = float(np.clip(self.mcpo_support_ratio, 0.0, 1.0))
        unique_sources = np.unique(source_values)
        for source in unique_sources:
            idx = np.flatnonzero(source_values == source)
            n = idx.size
            if n == 0:
                continue
            if n == 1:
                support_mask[idx] = True
                query_mask[idx] = True
                continue

            support_n = int(round(n * support_ratio))
            support_n = max(1, min(support_n, n - 1))
            perm = np.random.permutation(n)
            support_idx = idx[perm[:support_n]]
            query_idx = idx[perm[support_n:]]
            support_mask[support_idx] = True
            query_mask[query_idx] = True

        if not support_mask.any():
            support_mask[:] = True
        if not query_mask.any():
            query_mask = support_mask.copy()
        return support_mask, query_mask

    def _mcpo_finalize_rollout_phase(
        self,
        batch: DataProto,
        metrics: dict[str, float],
        timing_raw: dict[str, float],
        phase: str,
    ) -> tuple[DataProto, dict[str, list], dict[str, float]]:
        if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
            raise NotImplementedError("mcpo_resample_query does not support REMAX yet")

        self._tag_mcpo_phase(batch, phase)

        if "response_mask" not in batch.batch.keys():
            batch.batch["response_mask"] = compute_response_mask(batch)
        batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

        reward_extra_infos_dict: dict[str, list] = {}
        phase_metrics: dict[str, float] = {}

        reward_timer = f"reward_{phase}"
        with marked_timer(reward_timer, timing_raw, color="yellow"):
            if self.use_rm and "rm_scores" not in batch.batch.keys():
                if not self.use_reward_loop:
                    reward_tensor = self.rm_wg.compute_rm_score(batch)
                else:
                    assert self.reward_loop_manager is not None, "RewardLoopManager is None"
                    reward_tensor = self.reward_loop_manager.compute_rm_score(batch)
                batch = batch.union(reward_tensor)

            if self.config.reward_model.launch_reward_fn_async:
                future_reward = compute_reward_async.remote(data=batch, config=self.config, tokenizer=self.tokenizer)
            else:
                reward_tensor, reward_extra_infos_dict = self._compute_or_extract_reward(
                    batch, reward_fn=self.reward_fn, return_dict=False
                )

        rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
        bypass_recomputing_logprobs = rollout_corr_config and rollout_corr_config.get("bypass_mode", False)
        if bypass_recomputing_logprobs:
            from verl.trainer.ppo.rollout_corr_helper import apply_bypass_mode

            apply_bypass_mode(
                batch=batch,
                rollout_corr_config=rollout_corr_config,
                policy_loss_config=self.config.actor_rollout_ref.actor.policy_loss,
            )
        else:
            old_log_prob_timer = f"old_log_prob_{phase}"
            with marked_timer(old_log_prob_timer, timing_raw, color="blue"):
                old_log_prob, old_log_prob_mfu = self._compute_old_log_prob(batch)
                entropys = old_log_prob.batch["entropys"]
                response_masks = batch.batch["response_mask"]
                actor_config = self.config.actor_rollout_ref.actor
                entropy_agg = agg_loss(
                    loss_mat=entropys,
                    loss_mask=response_masks,
                    loss_agg_mode=actor_config.loss_agg_mode,
                    loss_scale_factor=actor_config.loss_scale_factor,
                )
                phase_metrics[f"actor/entropy_{phase}"] = entropy_agg.detach().item()
                phase_metrics[f"perf/mfu/actor_infer_{phase}"] = old_log_prob_mfu
                old_log_prob.batch.pop("entropys")
                batch = batch.union(old_log_prob)
                if phase == "query" and "rollout_log_probs" in batch.batch.keys():
                    from verl.utils.debug.metrics import calculate_debug_metrics

                    metrics.update(calculate_debug_metrics(batch))

        assert "old_log_probs" in batch.batch, f'"old_log_prob" not in {batch.batch.keys()=}'

        if self.use_reference_policy:
            ref_timer = f"ref_{phase}"
            with marked_timer(ref_timer, timing_raw, color="olive"):
                ref_log_prob = self._compute_ref_log_prob(batch)
                batch = batch.union(ref_log_prob)
            self._accumulate_timing(timing_raw, "ref", ref_timer)

        if self.use_critic:
            values_timer = f"values_{phase}"
            with marked_timer(values_timer, timing_raw, color="cyan"):
                values = self._compute_values(batch)
                batch = batch.union(values)
            self._accumulate_timing(timing_raw, "values", values_timer)

        adv_timer = f"adv_{phase}"
        with marked_timer(adv_timer, timing_raw, color="brown"):
            if self.config.reward_model.launch_reward_fn_async:
                reward_tensor, reward_extra_infos_dict = ray.get(future_reward)
            batch.batch["token_level_scores"] = reward_tensor

            if reward_extra_infos_dict:
                batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})

                algorithm_type = self.config.algorithm.get("algorithm_type", "grpo")
                if algorithm_type in ["gdpo", "maestro"]:
                    multi_reward_keys = ["format_score", "correctness_score", "length_score"]
                    for reward_key in multi_reward_keys:
                        if reward_key in reward_extra_infos_dict:
                            reward_values = reward_extra_infos_dict[reward_key]
                            if isinstance(reward_values, (list, np.ndarray)):
                                reward_tensor_multi = torch.zeros_like(reward_tensor)
                                reward_array = (
                                    np.array(reward_values) if isinstance(reward_values, list) else reward_values
                                )

                                for i in range(min(len(reward_array), reward_tensor_multi.shape[0])):
                                    reward_tensor_multi[i, -1] = float(reward_array[i])

                                key_name = reward_key.replace("_score", "")
                                batch.batch[f"token_level_scores_{key_name}"] = reward_tensor_multi
                                print(
                                    f"Stored multi-reward: token_level_scores_{key_name} "
                                    f"(shape: {reward_tensor_multi.shape})"
                                )

            if self.config.algorithm.use_kl_in_reward:
                batch, kl_metrics = apply_kl_penalty(
                    batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty
                )
                metrics.update(kl_metrics)
            else:
                batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

            loss_mode = self.config.actor_rollout_ref.actor.policy_loss.get("loss_mode", "vanilla")
            if loss_mode in {"real", "dp_mcpo_pc"}:
                seq_scores = batch.batch["token_level_scores"].sum(dim=-1)
                if loss_mode == "real":
                    batch.batch["seq_level_rewards"] = (seq_scores > 0).to(torch.float32)
                else:
                    batch.batch["seq_level_rewards"] = seq_scores.to(torch.float32)
                _, uid_inverse = np.unique(batch.non_tensor_batch["uid"], return_inverse=True)
                batch.batch["uid_int"] = torch.as_tensor(
                    uid_inverse,
                    dtype=torch.long,
                    device=batch.batch["token_level_scores"].device,
                )

            if (
                rollout_corr_config is not None
                and "rollout_log_probs" in batch.batch
                and not bypass_recomputing_logprobs
            ):
                from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_add_to_batch

                batch, is_metrics = compute_rollout_correction_and_add_to_batch(batch, rollout_corr_config)
                metrics.update(is_metrics)

            if self.algorithm_type == "maestro" and self.conductor is not None:
                with marked_timer(f"conductor_inference_{phase}", timing_raw, color="magenta"):
                    if "hidden_states" in batch.batch:
                        hidden_states = batch.batch["hidden_states"]
                    else:
                        batch_size = batch.batch["token_level_rewards"].shape[0]
                        hidden_dim = self.conductor.hidden_dim
                        device = batch.batch["token_level_rewards"].device
                        hidden_states = torch.zeros(batch_size, 1, hidden_dim, device=device)
                        print(
                            "Warning: hidden_states not found in batch. Using placeholder. "
                            "Please modify actor worker to return hidden states for MAESTRO."
                        )

                    self.conductor.eval()
                    with torch.no_grad():
                        conductor_weights, conductor_log_probs = self.conductor(hidden_states, sample=True)

                    batch.batch["conductor_weights"] = conductor_weights
                    batch.non_tensor_batch["conductor_log_probs"] = conductor_log_probs.cpu().numpy()
                    conductor_entropy = self.conductor.compute_entropy(hidden_states).mean().item()
                    metrics[f"maestro/conductor_entropy_{phase}"] = conductor_entropy

            if self.dp_mcpo_enable:
                with marked_timer(f"dp_mcpo_scores_{phase}", timing_raw, color="orange"):
                    self._compute_dp_mcpo_meta_scores(batch=batch, metrics=metrics)
            if self.flow_mcpo_enable:
                with marked_timer(f"flow_mcpo_scores_{phase}", timing_raw, color="green"):
                    self._compute_flow_mcpo_meta_scores(batch=batch, metrics=metrics)
            if self.dmc_grpo_enable:
                with marked_timer(f"dmc_grpo_scores_{phase}", timing_raw, color="cyan"):
                    self._compute_dmc_grpo_meta_scores(batch=batch, metrics=metrics)
            self._ensure_dp_mcpo_pc_scores(
                batch=batch,
                metrics=metrics,
                timing_raw=timing_raw,
                timer_name=f"dp_mcpo_scores_repair_{phase}",
            )

            norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)
            batch = compute_advantage(
                batch,
                adv_estimator=self.config.algorithm.adv_estimator,
                gamma=self.config.algorithm.gamma,
                lam=self.config.algorithm.lam,
                num_repeat=self.config.actor_rollout_ref.rollout.n,
                norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                config=self.config.algorithm,
            )

            if self.algorithm_type == "maestro" and self.conductor is not None:
                advantages_scalar = batch.batch["advantages"].sum(dim=-1)
                batch.non_tensor_batch["conductor_advantages"] = advantages_scalar.cpu().numpy()
                self.conductor_update_buffer.append(
                    {
                        "hidden_states": hidden_states.detach().cpu(),
                        "log_probs": batch.non_tensor_batch["conductor_log_probs"],
                        "advantages": batch.non_tensor_batch["conductor_advantages"],
                    }
                )
            if self.dp_mcpo_enable:
                self._append_dp_mcpo_adv_metrics(batch=batch, metrics=metrics)
            if self.dmc_grpo_enable:
                self._append_dmc_grpo_adv_metrics(batch=batch, metrics=metrics)
        self._accumulate_timing(timing_raw, "adv", adv_timer)

        return batch, reward_extra_infos_dict, phase_metrics

    def _build_mcpo_training_batch(
        self,
        batch: DataProto,
        gen_batch: DataProto,
        metrics: dict[str, float],
        timing_raw: dict[str, float],
    ) -> tuple[DataProto, dict[str, list]]:
        repeat_times = self.config.actor_rollout_ref.rollout.n
        merged_reward_extra_infos: dict[str, list] = {}
        support_seed_mask, query_seed_mask = self._mcpo_split_support_query_masks(batch)
        support_seed_batch = batch[support_seed_mask]
        query_seed_batch = batch[query_seed_mask]
        support_seed_gen_batch = gen_batch[support_seed_mask]
        query_seed_gen_batch = gen_batch[query_seed_mask]
        # DataProto indexing keeps a shared meta_info reference. Support/query phases mutate
        # meta_info independently (e.g. reward_extra_keys, global_token_num), so isolate them here
        # to avoid cross-phase contamination and union-time assertion failures.
        support_seed_batch.meta_info = deepcopy(support_seed_batch.meta_info)
        query_seed_batch.meta_info = deepcopy(query_seed_batch.meta_info)
        support_seed_gen_batch.meta_info = deepcopy(support_seed_gen_batch.meta_info)
        query_seed_gen_batch.meta_info = deepcopy(query_seed_gen_batch.meta_info)

        def _extract_source_values(seed_batch: DataProto) -> np.ndarray:
            if seed_batch.batch is not None and "source_id" in seed_batch.batch.keys():
                return seed_batch.batch["source_id"].detach().cpu().numpy()
            if "data_source" in seed_batch.non_tensor_batch:
                return np.asarray(seed_batch.non_tensor_batch["data_source"])
            return np.zeros((len(seed_batch),), dtype=np.int64)

        source_groups: list[tuple[np.ndarray, np.ndarray, str]] = []
        if self.mcpo_resample_query and len(support_seed_batch) > 0 and len(query_seed_batch) > 0:
            support_sources = _extract_source_values(support_seed_batch)
            query_sources = _extract_source_values(query_seed_batch)
            all_sources = np.unique(np.concatenate([support_sources, query_sources], axis=0))
            for source in all_sources:
                support_mask_local = support_sources == source
                query_mask_local = query_sources == source
                if not support_mask_local.any() or not query_mask_local.any():
                    continue
                source_groups.append((support_mask_local, query_mask_local, str(source)))

        if not source_groups:
            source_groups = [
                (
                    np.ones((len(support_seed_batch),), dtype=bool),
                    np.ones((len(query_seed_batch),), dtype=bool),
                    "all",
                )
            ]

        support_batches: list[DataProto] = []
        query_batches: list[DataProto] = []
        support_entropy_weighted = 0.0
        query_entropy_weighted = 0.0
        support_entropy_count = 0
        query_entropy_count = 0
        support_mfu_weighted = 0.0
        query_mfu_weighted = 0.0
        support_mfu_count = 0
        query_mfu_count = 0

        for group_idx, (support_mask_local, query_mask_local, _source_label) in enumerate(source_groups):
            local_support_seed_batch = support_seed_batch[support_mask_local]
            local_query_seed_batch = query_seed_batch[query_mask_local]
            local_support_seed_gen_batch = support_seed_gen_batch[support_mask_local]
            local_query_seed_gen_batch = query_seed_gen_batch[query_mask_local]

            if len(local_support_seed_batch) == 0 or len(local_query_seed_batch) == 0:
                continue

            local_support_seed_batch.meta_info = deepcopy(local_support_seed_batch.meta_info)
            local_query_seed_batch.meta_info = deepcopy(local_query_seed_batch.meta_info)
            local_support_seed_gen_batch.meta_info = deepcopy(local_support_seed_gen_batch.meta_info)
            local_query_seed_gen_batch.meta_info = deepcopy(local_query_seed_gen_batch.meta_info)

            support_gen_batch = local_support_seed_gen_batch.repeat(repeat_times=repeat_times, interleave=True)
            gen_support_timer = f"gen_support_{group_idx}"
            with marked_timer(gen_support_timer, timing_raw, color="red"):
                if not self.async_rollout_mode:
                    support_gen_output = self.actor_rollout_wg.generate_sequences(support_gen_batch)
                else:
                    support_gen_output = self.async_rollout_manager.generate_sequences(support_gen_batch)
                timing_raw.update(
                    {f"{k}/support": v for k, v in support_gen_output.meta_info.get("timing", {}).items()}
                )
                timing_raw["gen_support_model"] = support_gen_output.meta_info.get("timing", {}).get(
                    "generate_sequences", 0.0
                )
                support_gen_output.meta_info.pop("timing", None)
            self._accumulate_timing(timing_raw, "gen", gen_support_timer)

            local_support_batch = local_support_seed_batch.repeat(repeat_times=repeat_times, interleave=True)
            local_support_batch = local_support_batch.union(support_gen_output)
            local_support_batch, support_reward_extra_infos, support_phase_metrics = self._mcpo_finalize_rollout_phase(
                local_support_batch,
                metrics=metrics,
                timing_raw=timing_raw,
                phase="support",
            )
            self._merge_reward_extra_infos(merged_reward_extra_infos, support_reward_extra_infos)

            support_n = len(local_support_batch)
            if "actor/entropy_support" in support_phase_metrics and support_n > 0:
                support_entropy_weighted += support_phase_metrics["actor/entropy_support"] * support_n
                support_entropy_count += support_n
            if "perf/mfu/actor_infer_support" in support_phase_metrics and support_n > 0:
                support_mfu_weighted += support_phase_metrics["perf/mfu/actor_infer_support"] * support_n
                support_mfu_count += support_n

            query_gen_batch = local_query_seed_gen_batch.repeat(repeat_times=repeat_times, interleave=True)
            if self.mcpo_resample_query:
                try:
                    prepare_output = self.actor_rollout_wg.prepare_mcpo_adapted_rollout(local_support_batch)
                    metrics.update(self._reduce_worker_metrics(prepare_output))

                    gen_query_timer = f"gen_query_{group_idx}"
                    with marked_timer(gen_query_timer, timing_raw, color="red"):
                        if not self.async_rollout_mode:
                            query_gen_output = self.actor_rollout_wg.generate_sequences(query_gen_batch)
                        else:
                            query_gen_output = self.async_rollout_manager.generate_sequences(query_gen_batch)
                        timing_raw.update(
                            {f"{k}/query": v for k, v in query_gen_output.meta_info.get("timing", {}).items()}
                        )
                        timing_raw["gen_query_model"] = query_gen_output.meta_info.get("timing", {}).get(
                            "generate_sequences", 0.0
                        )
                        query_gen_output.meta_info.pop("timing", None)
                    self._accumulate_timing(timing_raw, "gen", gen_query_timer)
                finally:
                    clear_output = self.actor_rollout_wg.clear_mcpo_adapted_rollout()
                    metrics.update(self._reduce_worker_metrics(clear_output))
            else:
                gen_query_timer = f"gen_query_{group_idx}"
                with marked_timer(gen_query_timer, timing_raw, color="red"):
                    if not self.async_rollout_mode:
                        query_gen_output = self.actor_rollout_wg.generate_sequences(query_gen_batch)
                    else:
                        query_gen_output = self.async_rollout_manager.generate_sequences(query_gen_batch)
                    timing_raw.update(
                        {f"{k}/query": v for k, v in query_gen_output.meta_info.get("timing", {}).items()}
                    )
                    timing_raw["gen_query_model"] = query_gen_output.meta_info.get("timing", {}).get(
                        "generate_sequences", 0.0
                    )
                    query_gen_output.meta_info.pop("timing", None)
                self._accumulate_timing(timing_raw, "gen", gen_query_timer)

            local_query_batch = local_query_seed_batch.repeat(repeat_times=repeat_times, interleave=True)
            local_query_batch = local_query_batch.union(query_gen_output)
            local_query_batch, query_reward_extra_infos, query_phase_metrics = self._mcpo_finalize_rollout_phase(
                local_query_batch,
                metrics=metrics,
                timing_raw=timing_raw,
                phase="query",
            )
            self._merge_reward_extra_infos(merged_reward_extra_infos, query_reward_extra_infos)

            query_n = len(local_query_batch)
            if "actor/entropy_query" in query_phase_metrics and query_n > 0:
                query_entropy_weighted += query_phase_metrics["actor/entropy_query"] * query_n
                query_entropy_count += query_n
            if "perf/mfu/actor_infer_query" in query_phase_metrics and query_n > 0:
                query_mfu_weighted += query_phase_metrics["perf/mfu/actor_infer_query"] * query_n
                query_mfu_count += query_n

            metrics[f"actor/mcpo/task_{group_idx}_support_size"] = float(support_n)
            metrics[f"actor/mcpo/task_{group_idx}_query_size"] = float(query_n)

            local_support_batch.meta_info = {}
            local_query_batch.meta_info = {}
            support_batches.append(local_support_batch)
            query_batches.append(local_query_batch)

        if not support_batches or not query_batches:
            raise RuntimeError("MCPO failed to build support/query batches for actor update")

        support_batch = DataProto.concat(support_batches) if len(support_batches) > 1 else support_batches[0]
        query_batch = DataProto.concat(query_batches) if len(query_batches) > 1 else query_batches[0]

        if support_entropy_count > 0:
            metrics["actor/entropy_support"] = support_entropy_weighted / support_entropy_count
        if query_entropy_count > 0:
            metrics["actor/entropy_query"] = query_entropy_weighted / query_entropy_count
        if support_mfu_count > 0:
            metrics["perf/mfu/actor_infer_support"] = support_mfu_weighted / support_mfu_count
        if query_mfu_count > 0:
            metrics["perf/mfu/actor_infer_query"] = query_mfu_weighted / query_mfu_count

        if "actor/entropy_support" in metrics and "actor/entropy_query" in metrics:
            support_n = max(len(support_batch), 1)
            query_n = max(len(query_batch), 1)
            metrics["actor/entropy"] = (
                metrics["actor/entropy_support"] * support_n + metrics["actor/entropy_query"] * query_n
            ) / (support_n + query_n)
        if "perf/mfu/actor_infer_support" in metrics and "perf/mfu/actor_infer_query" in metrics:
            metrics["perf/mfu/actor_infer"] = 0.5 * (
                metrics["perf/mfu/actor_infer_support"] + metrics["perf/mfu/actor_infer_query"]
            )
        metrics["actor/mcpo_query_resampled"] = 1.0 if self.mcpo_resample_query else 0.0
        metrics["actor/mcpo_num_task_groups"] = float(len(source_groups))

        combined_batch = DataProto.concat([support_batch, query_batch])
        combined_batch.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
        if self.config.trainer.balance_batch:
            self._balance_batch(combined_batch, metrics=metrics)
        combined_batch.meta_info["global_token_num"] = torch.sum(combined_batch.batch["attention_mask"], dim=-1).tolist()
        return combined_batch, merged_reward_extra_infos

    def _update_critic(self, batch: DataProto) -> DataProto:
        if self.use_legacy_worker_impl == "disable":
            batch_td = batch.to_tensordict()
            # step 2: convert from padding to no-padding
            batch_td = left_right_2_no_padding(batch_td)
            ppo_mini_batch_size = self.config.critic.ppo_mini_batch_size
            ppo_mini_batch_size = ppo_mini_batch_size * self.config.actor_rollout_ref.rollout.n
            ppo_epochs = self.config.critic.ppo_epochs
            seed = self.config.critic.data_loader_seed
            shuffle = self.config.critic.shuffle
            tu.assign_non_tensor(
                batch_td,
                global_batch_size=ppo_mini_batch_size,
                mini_batch_size=ppo_mini_batch_size,
                epochs=ppo_epochs,
                seed=seed,
                dataloader_kwargs={"shuffle": shuffle},
            )

            output = self.critic_wg.train_mini_batch(batch_td)
            output = output.get()
            output = tu.get(output, "metrics")
            output = rename_dict(output, "critic/")
            # modify key name
            output["perf/mfu/critic"] = output.pop("critic/mfu")
            critic_output = DataProto.from_single_dict(data={}, meta_info={"metrics": output})
        else:
            critic_output = self.critic_wg.update_critic(batch)
        return critic_output

    def _update_conductor(self):
        """
        Update Conductor network using REINFORCE-style meta-learning.
        
        Uses GRPO advantages as meta-reward signal to update Conductor weights.
        Implements asynchronous dual-time-scale update as described in MAESTRO paper.
        """
        if not self.conductor_update_buffer:
            return
        
        # Aggregate data from buffer
        all_hidden_states = []
        all_log_probs = []
        all_advantages = []
        
        for item in self.conductor_update_buffer:
            all_hidden_states.append(item["hidden_states"])
            all_log_probs.append(item["log_probs"])
            all_advantages.append(item["advantages"])
        
        # Concatenate and move to device
        device = next(self.conductor.parameters()).device
        hidden_states = torch.cat(all_hidden_states, dim=0).to(device)  # (N*G, hidden_dim)
        log_probs = torch.cat([torch.from_numpy(lp) for lp in all_log_probs], dim=0).to(device)  # (N*G,)
        advantages = torch.cat([torch.from_numpy(adv) for adv in all_advantages], dim=0).to(device)  # (N*G,)
        
        # Clear buffer
        self.conductor_update_buffer = []
        
        # Update Conductor network
        self.conductor.train()
        self.conductor_optimizer.zero_grad()
        
        # REINFORCE-style meta-loss: L = -E[A * log π_φ(a|h)] - λ_ent * H(π_φ)
        # We maximize, so loss = -objective
        meta_loss = -(advantages * log_probs).mean()
        
        # Add entropy regularization
        conductor_entropy = self.conductor.compute_entropy(hidden_states).mean()
        entropy_loss = -self.conductor_entropy_coef * conductor_entropy
        
        total_loss = meta_loss + entropy_loss
        
        # Backward and update
        total_loss.backward()
        self.conductor_optimizer.step()
        
        # Log metrics
        print(f"Conductor meta-update: meta_loss={meta_loss.item():.4f}, "
              f"entropy_loss={entropy_loss.item():.4f}, "
              f"total_loss={total_loss.item():.4f}, "
              f"entropy={conductor_entropy.item():.4f}")

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0

        # load checkpoint before doing anything
        self._load_checkpoint()

        current_epoch = self.global_steps // len(self.train_dataloader)

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        if self.config.actor_rollout_ref.rollout.get("skip_rollout", False):
            rollout_skip = RolloutSkip(self.config, self.actor_rollout_wg)
            rollout_skip.wrap_generate_sequences()

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None
        self.max_steps_duration = 0

        prev_step_profile = False
        curr_step_profile = (
            self.global_steps in self.config.global_profiler.steps
            if self.config.global_profiler.steps is not None
            else False
        )
        next_step_profile = False

        for epoch in range(current_epoch, self.config.trainer.total_epochs):
            # Update epoch for GroupedBatchSampler if using custom wrapper
            if hasattr(self.train_dataloader, 'set_epoch'):
                self.train_dataloader.set_epoch(epoch)
            
            for batch_dict in self.train_dataloader:
                if hasattr(self.actor_rollout_wg, "async_calls_finalize_fn_exec"):
                    self.actor_rollout_wg.async_calls_finalize_fn_exec(blocking=False)
                metrics = {}
                timing_raw = {}

                with marked_timer("start_profile", timing_raw):
                    self._start_profiling(
                        not prev_step_profile and curr_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )
                batch: DataProto = DataProto.from_single_dict(batch_dict)
                batch.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
                self._ensure_source_id_tensor(batch)

                # add uid to batch
                batch.non_tensor_batch["uid"] = np.array(
                    [str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object
                )
                
                # Print data_source for each batch (useful for grouped sampling)
                if "data_source" in batch.non_tensor_batch:
                    data_sources = batch.non_tensor_batch["data_source"]
                    if isinstance(data_sources, np.ndarray):
                        unique_sources = np.unique(data_sources)
                        source_counts = {src: np.sum(data_sources == src) for src in unique_sources}
                        print(f"[Batch {self.global_steps}] data_source: {source_counts}")
                        # Also show in tqdm postfix so it appears in logs/progress output.
                        try:
                            if len(unique_sources) == 1:
                                progress_bar.set_postfix_str(f"data_source={unique_sources[0]}", refresh=False)
                            else:
                                progress_bar.set_postfix_str(f"data_source={source_counts}", refresh=False)
                        except Exception:
                            pass
                    else:
                        print(f"[Batch {self.global_steps}] data_source: {data_sources}")
                        try:
                            progress_bar.set_postfix_str(f"data_source={data_sources}", refresh=False)
                        except Exception:
                            pass

                gen_batch = self._get_gen_batch(batch)

                # pass global_steps to trace
                gen_batch.meta_info["global_steps"] = self.global_steps
                gen_batch_output = gen_batch.repeat(
                    repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True
                )
                use_mcpo_staged_batch = self.mcpo_enable

                is_last_step = self.global_steps >= self.total_training_steps
                with marked_timer("step", timing_raw):
                    reward_extra_infos_dict: dict[str, list] = {}
                    if use_mcpo_staged_batch:
                        batch, reward_extra_infos_dict = self._build_mcpo_training_batch(
                            batch=batch,
                            gen_batch=gen_batch,
                            metrics=metrics,
                            timing_raw=timing_raw,
                        )
                    else:
                        # generate a batch
                        with marked_timer("gen", timing_raw, color="red"):
                            if not self.async_rollout_mode:
                                gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch_output)
                            else:
                                gen_batch_output = self.async_rollout_manager.generate_sequences(gen_batch_output)

                            timing_raw.update(gen_batch_output.meta_info["timing"])
                            gen_batch_output.meta_info.pop("timing", None)

                        if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                            if self.reward_fn is None:
                                raise ValueError("A reward_fn is required for REMAX advantage estimation.")

                            with marked_timer("gen_max", timing_raw, color="purple"):
                                gen_baseline_batch = deepcopy(gen_batch)
                                gen_baseline_batch.meta_info["do_sample"] = False
                                if not self.async_rollout_mode:
                                    gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)
                                else:
                                    gen_baseline_output = self.async_rollout_manager.generate_sequences(gen_baseline_batch)
                                batch = batch.union(gen_baseline_output)
                                # compute reward model score on batch
                                rm_scores = None
                                if self.use_rm and "rm_scores" not in batch.batch.keys():
                                    if not self.use_reward_loop:
                                        rm_scores = self.rm_wg.compute_rm_score(batch)
                                    else:
                                        assert self.reward_loop_manager is not None, "RewardLoopManager is None"
                                        rm_scores = self.reward_loop_manager.compute_rm_score(batch)
                                    batch = batch.union(rm_scores)

                                # Compute or extract reward for REMAX baseline
                                reward_baseline_tensor = self._compute_or_extract_reward(
                                    batch, reward_fn=self.reward_fn, sum_reward=True
                                )

                                keys_to_pop = set(gen_baseline_output.batch.keys())
                                if rm_scores is not None:
                                    keys_to_pop.update(rm_scores.batch.keys())
                                batch.pop(batch_keys=list(keys_to_pop))

                                batch.batch["reward_baselines"] = reward_baseline_tensor

                                del rm_scores, gen_baseline_batch, gen_baseline_output
                        # repeat to align with repeated responses in rollout
                        batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                        batch = batch.union(gen_batch_output)

                        if "response_mask" not in batch.batch.keys():
                            batch.batch["response_mask"] = compute_response_mask(batch)
                        # Balance the number of valid tokens across DP ranks.
                        # NOTE: This usually changes the order of data in the `batch`,
                        # which won't affect the advantage calculation (since it's based on uid),
                        # but might affect the loss calculation (due to the change of mini-batching).
                        if self.config.trainer.balance_batch:
                            self._balance_batch(batch, metrics=metrics)

                        # compute global_valid tokens
                        batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                        with marked_timer("reward", timing_raw, color="yellow"):
                            # compute reward model score
                            if self.use_rm and "rm_scores" not in batch.batch.keys():
                                if not self.use_reward_loop:
                                    reward_tensor = self.rm_wg.compute_rm_score(batch)
                                else:
                                    assert self.reward_loop_manager is not None, "RewardLoopManager is None"
                                    reward_tensor = self.reward_loop_manager.compute_rm_score(batch)
                                batch = batch.union(reward_tensor)

                            # Compute or extract reward for training
                            if self.config.reward_model.launch_reward_fn_async:
                                future_reward = compute_reward_async.remote(
                                    data=batch, config=self.config, tokenizer=self.tokenizer
                                )
                            else:
                                reward_tensor, reward_extra_infos_dict = self._compute_or_extract_reward(
                                    batch, reward_fn=self.reward_fn, return_dict=False
                                )

                        # Operating Mode Selection:
                        # - Bypass mode: Sets old_log_probs = rollout_log_probs (2 policies: π_rollout, π_θ)
                        # - Decoupled mode: Recomputes old_log_probs as proximal anchor (3 policies: π_rollout, π_old, π_θ)
                        #   Note: π_old computed once per data batch, serves as stable reference during mini-batch updates
                        rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
                        bypass_recomputing_logprobs = rollout_corr_config and rollout_corr_config.get("bypass_mode", False)
                        if bypass_recomputing_logprobs:  # Use `rollout_log_probs`
                            from verl.trainer.ppo.rollout_corr_helper import apply_bypass_mode

                            apply_bypass_mode(
                                batch=batch,
                                rollout_corr_config=rollout_corr_config,
                                policy_loss_config=self.config.actor_rollout_ref.actor.policy_loss,
                            )
                        else:  # Recompute old_log_probs
                            with marked_timer("old_log_prob", timing_raw, color="blue"):
                                old_log_prob, old_log_prob_mfu = self._compute_old_log_prob(batch)
                                entropys = old_log_prob.batch["entropys"]
                                response_masks = batch.batch["response_mask"]
                                actor_config = self.config.actor_rollout_ref.actor
                                entropy_agg = agg_loss(
                                    loss_mat=entropys,
                                    loss_mask=response_masks,
                                    loss_agg_mode=actor_config.loss_agg_mode,
                                    loss_scale_factor=actor_config.loss_scale_factor,
                                )
                                old_log_prob_metrics = {
                                    "actor/entropy": entropy_agg.detach().item(),
                                    "perf/mfu/actor_infer": old_log_prob_mfu,
                                }
                                metrics.update(old_log_prob_metrics)
                                old_log_prob.batch.pop("entropys")
                                policy_loss = actor_config.policy_loss
                                if (
                                    policy_loss.get("gradient_mcpo_enable", False)
                                    and policy_loss.get("gradient_mcpo_entropy_source") == "old_policy"
                                ):
                                    old_log_prob.batch["mcpo_old_policy_entropy"] = entropys
                                batch = batch.union(old_log_prob)
                                if "rollout_log_probs" in batch.batch.keys():
                                    # TODO: we may want to add diff of probs too.
                                    from verl.utils.debug.metrics import calculate_debug_metrics

                                    metrics.update(calculate_debug_metrics(batch))

                        assert "old_log_probs" in batch.batch, f'"old_log_prob" not in {batch.batch.keys()=}'

                        if self.use_reference_policy:
                            # compute reference log_prob
                            with marked_timer(str(Role.RefPolicy), timing_raw, color="olive"):
                                ref_log_prob = self._compute_ref_log_prob(batch)
                                batch = batch.union(ref_log_prob)

                        # compute values
                        if self.use_critic:
                            with marked_timer("values", timing_raw, color="cyan"):
                                values = self._compute_values(batch)
                                batch = batch.union(values)

                        with marked_timer("adv", timing_raw, color="brown"):
                            # we combine with rule-based rm
                            reward_extra_infos_dict: dict[str, list]
                            if self.config.reward_model.launch_reward_fn_async:
                                reward_tensor, reward_extra_infos_dict = ray.get(future_reward)
                            batch.batch["token_level_scores"] = reward_tensor

                            if reward_extra_infos_dict:
                                batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})
                                
                                # For GDPO/MAESTRO: Extract multiple rewards from reward_extra_info
                                # and store them as separate token_level_scores_* keys
                                algorithm_type = self.config.algorithm.get("algorithm_type", "grpo")
                                if algorithm_type in ["gdpo", "maestro"]:
                                    # Check if we have multiple reward components
                                    multi_reward_keys = ["format_score", "correctness_score", "length_score"]
                                    
                                    for reward_key in multi_reward_keys:
                                        if reward_key in reward_extra_infos_dict:
                                            # Convert list to tensor and expand to token level
                                            reward_values = reward_extra_infos_dict[reward_key]
                                            if isinstance(reward_values, (list, np.ndarray)):
                                                # Create token-level reward tensor (same shape as reward_tensor)
                                                reward_tensor_multi = torch.zeros_like(reward_tensor)
                                                reward_array = np.array(reward_values) if isinstance(reward_values, list) else reward_values
                                                
                                                for i in range(min(len(reward_array), reward_tensor_multi.shape[0])):
                                                    # Place reward at EOS position (last valid token)
                                                    reward_tensor_multi[i, -1] = float(reward_array[i])
                                                
                                                # Store with key name: token_level_scores_format, token_level_scores_correctness, etc.
                                                key_name = reward_key.replace("_score", "")
                                                batch.batch[f"token_level_scores_{key_name}"] = reward_tensor_multi
                                                print(f"Stored multi-reward: token_level_scores_{key_name} (shape: {reward_tensor_multi.shape})")

                            # compute rewards. apply_kl_penalty if available
                            if self.config.algorithm.use_kl_in_reward:
                                batch, kl_metrics = apply_kl_penalty(
                                    batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty
                                )
                                metrics.update(kl_metrics)
                            else:
                                batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                            # Prepare sequence-level labels/group ids for group-wise policy losses (e.g., REAL / DP-MCPO-PC)
                            loss_mode = self.config.actor_rollout_ref.actor.policy_loss.get("loss_mode", "vanilla")
                            if loss_mode in {"real", "dp_mcpo_pc"}:
                                seq_scores = batch.batch["token_level_scores"].sum(dim=-1)
                                if loss_mode == "real":
                                    batch.batch["seq_level_rewards"] = (seq_scores > 0).to(torch.float32)
                                else:
                                    batch.batch["seq_level_rewards"] = seq_scores.to(torch.float32)
                                _, uid_inverse = np.unique(batch.non_tensor_batch["uid"], return_inverse=True)
                                batch.batch["uid_int"] = torch.as_tensor(
                                    uid_inverse,
                                    dtype=torch.long,
                                    device=batch.batch["token_level_scores"].device,
                                )

                            if self.dp_mcpo_enable:
                                with marked_timer("dp_mcpo_scores", timing_raw, color="orange"):
                                    self._compute_dp_mcpo_meta_scores(batch=batch, metrics=metrics)
                            if self.flow_mcpo_enable:
                                with marked_timer("flow_mcpo_scores", timing_raw, color="green"):
                                    self._compute_flow_mcpo_meta_scores(batch=batch, metrics=metrics)
                            if self.dmc_grpo_enable:
                                with marked_timer("dmc_grpo_scores", timing_raw, color="cyan"):
                                    self._compute_dmc_grpo_meta_scores(batch=batch, metrics=metrics)
                            if self.causal_mcpo_enable:
                                with marked_timer("causal_mcpo_scores", timing_raw, color="teal"):
                                    self._compute_causal_mcpo_meta_scores(batch=batch, metrics=metrics)
                            self._ensure_dp_mcpo_pc_scores(
                                batch=batch,
                                metrics=metrics,
                                timing_raw=timing_raw,
                                timer_name="dp_mcpo_scores_repair",
                            )

                            # Compute rollout correction: IS weights, rejection sampling, and metrics
                            # Only runs in decoupled mode (computes once per batch using stable π_old)
                            # In bypass mode, this is skipped - actor computes metrics from evolving π_θ vs π_rollout
                            if (
                                rollout_corr_config is not None
                                and "rollout_log_probs" in batch.batch
                                and not bypass_recomputing_logprobs  # Only in decoupled mode
                            ):
                                from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_add_to_batch

                                # Compute IS weights, apply rejection sampling, compute metrics
                                batch, is_metrics = compute_rollout_correction_and_add_to_batch(batch, rollout_corr_config)
                                # IS and off-policy metrics already have rollout_corr/ prefix
                                metrics.update(is_metrics)

                            # For MAESTRO: Compute Conductor weights before computing advantages
                            if self.algorithm_type == "maestro" and self.conductor is not None:
                                with marked_timer("conductor_inference", timing_raw, color="magenta"):
                                    # Get hidden states from batch (assumed to be stored by actor worker)
                                    # If not available, use a placeholder (users need to modify actor worker to return hidden states)
                                    if "hidden_states" in batch.batch:
                                        hidden_states = batch.batch["hidden_states"]  # (bs, seq_len, hidden_dim)
                                    else:
                                        # Fallback: use a placeholder (users should modify actor worker to return hidden states)
                                        # For now, we'll use a zero tensor as placeholder
                                        batch_size = batch.batch["token_level_rewards"].shape[0]
                                        hidden_dim = self.conductor.hidden_dim
                                        device = batch.batch["token_level_rewards"].device
                                        hidden_states = torch.zeros(batch_size, 1, hidden_dim, device=device)
                                        print("Warning: hidden_states not found in batch. Using placeholder. "
                                              "Please modify actor worker to return hidden states for MAESTRO.")
                                    
                                    # Compute Conductor weights
                                    self.conductor.eval()
                                    with torch.no_grad():
                                        conductor_weights, conductor_log_probs = self.conductor(
                                            hidden_states, sample=True
                                        )  # (bs, num_rewards), (bs,)
                                    
                                    # Store weights and log_probs for meta-update
                                    batch.batch["conductor_weights"] = conductor_weights
                                    batch.non_tensor_batch["conductor_log_probs"] = conductor_log_probs.cpu().numpy()
                                    
                                    # Log Conductor entropy
                                    conductor_entropy = self.conductor.compute_entropy(hidden_states).mean().item()
                                    metrics["maestro/conductor_entropy"] = conductor_entropy

                            # compute advantages, executed on the driver process
                            norm_adv_by_std_in_grpo = self.config.algorithm.get(
                                "norm_adv_by_std_in_grpo", True
                            )  # GRPO adv normalization factor

                            batch = compute_advantage(
                                batch,
                                adv_estimator=self.config.algorithm.adv_estimator,
                                gamma=self.config.algorithm.gamma,
                                lam=self.config.algorithm.lam,
                                num_repeat=self.config.actor_rollout_ref.rollout.n,
                                norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                                config=self.config.algorithm,
                            )
                            # Multi-domain GRPO can only update a prompt group when its verifier
                            # outcomes create non-zero relative advantages. Track this support
                            # explicitly so transfer gains are not conflated with task imbalance.
                            advantages = batch.batch["advantages"].detach()
                            response_mask = batch.batch.get("response_mask", None)
                            if response_mask is None:
                                response_mask = compute_response_mask(batch)
                            active_responses = (
                                (advantages.abs() * response_mask.to(advantages.dtype)).sum(dim=-1) > 1e-8
                            ).cpu().numpy()
                            metrics["grpo/active_response_ratio"] = float(active_responses.mean())
                            metrics["grpo/zero_advantage_response_ratio"] = float(1.0 - active_responses.mean())
                            raw_sources = batch.non_tensor_batch.get("data_source", None)
                            raw_uids = batch.non_tensor_batch.get("uid", None)
                            if raw_sources is not None and len(raw_sources) == len(active_responses):
                                sources = np.asarray(raw_sources, dtype=object)
                                for source in np.unique(sources):
                                    source_mask = sources == source
                                    source_key = "".join(
                                        char if char.isalnum() else "_" for char in str(source).lower()
                                    ).strip("_") or "unknown"
                                    metrics[f"grpo/domain_{source_key}/active_response_ratio"] = float(
                                        active_responses[source_mask].mean()
                                    )
                                    metrics[f"grpo/domain_{source_key}/zero_advantage_response_ratio"] = float(
                                        1.0 - active_responses[source_mask].mean()
                                    )
                                if raw_uids is not None and len(raw_uids) == len(active_responses):
                                    uids = np.asarray(raw_uids, dtype=object)
                                    prompt_active: list[bool] = []
                                    prompt_sources: list[object] = []
                                    for uid in np.unique(uids):
                                        uid_indices = np.flatnonzero(uids == uid)
                                        prompt_active.append(bool(active_responses[uid_indices].any()))
                                        prompt_sources.append(sources[uid_indices[0]])
                                    prompt_active_array = np.asarray(prompt_active, dtype=bool)
                                    metrics["grpo/active_prompt_ratio"] = float(prompt_active_array.mean())
                                    metrics["grpo/zero_advantage_prompt_ratio"] = float(1.0 - prompt_active_array.mean())
                                    prompt_sources_array = np.asarray(prompt_sources, dtype=object)
                                    for source in np.unique(prompt_sources_array):
                                        source_mask = prompt_sources_array == source
                                        source_key = "".join(
                                            char if char.isalnum() else "_" for char in str(source).lower()
                                        ).strip("_") or "unknown"
                                        metrics[f"grpo/domain_{source_key}/active_prompt_ratio"] = float(
                                            prompt_active_array[source_mask].mean()
                                        )
                                        metrics[f"grpo/domain_{source_key}/zero_advantage_prompt_ratio"] = float(
                                            1.0 - prompt_active_array[source_mask].mean()
                                        )
                            if self.atomic_mcpo_enable:
                                if self.atomic_mcpo_bank is None:
                                    raise RuntimeError("MCPO is enabled but the atomic teacher bank is not initialized")
                                with marked_timer("mcpo_teacher_bank", timing_raw, color="blue"):
                                    mcpo_descriptors, mcpo_metrics, mcpo_example_logs = self.atomic_mcpo_bank.prepare_batch(
                                        batch=batch, step=self.global_steps
                                    )
                                    batch.non_tensor_batch.update(mcpo_descriptors)
                                    metrics.update(mcpo_metrics)
                                print(
                                    f"[MCPO][step={self.global_steps}] "
                                    f"bank={int(mcpo_metrics['mcpo/bank_responses'])} "
                                    f"anchors={int(mcpo_metrics['mcpo/anchor_responses'])} "
                                    f"gpu={int(mcpo_metrics['mcpo/gpu_active'])}x{int(mcpo_metrics['mcpo/gpu_devices'])} "
                                    f"gpu_s={mcpo_metrics['mcpo/gpu_match_seconds']:.3f} "
                                    f"entropy_tokens={int(mcpo_metrics['mcpo/entropy_candidate_tokens'])} "
                                    f"entropy_ratio={mcpo_metrics['mcpo/entropy_candidate_token_ratio']:.3f} "
                                    f"entropy_spans={int(mcpo_metrics['mcpo/entropy_spans'])} "
                                    f"entropy_drop={mcpo_metrics['mcpo/entropy_span_drop_mean']:.3f} "
                                    f"entropy_rejected={int(mcpo_metrics['mcpo/entropy_rejected_responses'])} "
                                    f"pos_examples={int(mcpo_metrics['mcpo/positive_examples'])} "
                                    f"neg_examples={int(mcpo_metrics['mcpo/negative_examples'])} "
                                    f"cross_examples={int(mcpo_metrics['mcpo/cross_domain_examples'])} "
                                    f"valid_tokens={int(mcpo_metrics['mcpo/valid_anchor_tokens'])} "
                                    f"loss_entropy={mcpo_metrics['mcpo/loss_anchor_entropy_mean']:.3f} "
                                    f"events={int(mcpo_metrics['mcpo/teacher_events'])} "
                                    f"cross_events={int(mcpo_metrics['mcpo/cross_domain_teacher_events'])} "
                                    f"structured_completion={int(mcpo_metrics['mcpo/structured_contrast_completion_events'])} core_miss={int(mcpo_metrics['mcpo/entropy_core_miss_examples_removed'])} "
                                    f"prepare_s={mcpo_metrics['mcpo/prepare_seconds']:.3f}",
                                    flush=True,
                                )
                                for domain_summary in self.atomic_mcpo_bank.last_domain_summaries:
                                    print(domain_summary, flush=True)
                                for mcpo_example_log in mcpo_example_logs:
                                    print(mcpo_example_log, flush=True)
                            if self.dp_mcpo_enable:
                                self._append_dp_mcpo_adv_metrics(batch=batch, metrics=metrics)
                            if self.dmc_grpo_enable:
                                self._append_dmc_grpo_adv_metrics(batch=batch, metrics=metrics)
                            
                            # For MAESTRO: Store advantages for meta-update
                            if self.algorithm_type == "maestro" and self.conductor is not None:
                                # Store sequence-level advantages for meta-update
                                advantages_scalar = batch.batch["advantages"].sum(dim=-1)  # (bs,)
                                batch.non_tensor_batch["conductor_advantages"] = advantages_scalar.cpu().numpy()
                                
                                # Buffer for meta-update (collect over multiple steps)
                                self.conductor_update_buffer.append({
                                    "hidden_states": hidden_states.detach().cpu(),
                                    "log_probs": batch.non_tensor_batch["conductor_log_probs"],
                                    "advantages": batch.non_tensor_batch["conductor_advantages"],
                                })

                    # update critic
                    if self.use_critic:
                        with marked_timer("update_critic", timing_raw, color="pink"):
                            critic_output = self._update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    # implement critic warmup
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        self._ensure_dp_mcpo_pc_scores(
                            batch=batch,
                            metrics=metrics,
                            timing_raw=timing_raw,
                            timer_name="dp_mcpo_scores_pre_actor",
                        )
                        # update actor
                        with marked_timer("update_actor", timing_raw, color="red"):
                            actor_output = self._update_actor(batch)
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)
                        mcpo_weighted = float(actor_output_metrics.get("actor/mcpo_weighted_loss", 0.0) or 0.0)
                        pg_loss = float(actor_output_metrics.get("actor/pg_loss", 0.0) or 0.0)
                        pg_abs = float(actor_output_metrics.get("actor/pg_abs_loss", 0.0) or 0.0)
                        metrics["actor/mcpo_to_pg_loss_ratio"] = abs(mcpo_weighted) / max(abs(pg_loss), 1e-12)
                        metrics["actor/mcpo_to_pg_abs_micro_loss_ratio"] = abs(mcpo_weighted) / max(pg_abs, 1e-12)
                        for scope in ("same", "cross"):
                            active_fraction = float(
                                actor_output_metrics.get(f"actor/mcpo_{scope}_active_microbatch", 0.0) or 0.0
                            )
                            metrics[f"actor/mcpo_{scope}_active_microbatch_fraction"] = active_fraction
                            weighted_scope = float(
                                actor_output_metrics.get(f"actor/mcpo_{scope}_weighted_loss", 0.0) or 0.0
                            )
                            metrics[f"actor/mcpo_{scope}_weighted_loss_when_active"] = (
                                weighted_scope / max(active_fraction, 1e-12)
                                if active_fraction > 0.0
                                else 0.0
                            )
                        
                        # For MAESTRO: Update Conductor network asynchronously
                        if self.algorithm_type == "maestro" and self.conductor is not None:
                            self.conductor_update_step += 1
                            if self.conductor_update_step % self.conductor_meta_update_freq == 0:
                                with marked_timer("update_conductor", timing_raw, color="orange"):
                                    self._update_conductor()
                                    metrics["maestro/conductor_update_step"] = self.conductor_update_step

                    # Log rollout generations if enabled
                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    if rollout_data_dir:
                        self._log_rollout_data(batch, reward_extra_infos_dict, timing_raw, rollout_data_dir)

                # validate
                val_metrics: dict = {}
                if (
                    self.val_reward_fn is not None
                    and self.config.trainer.test_freq > 0
                    and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0)
                ):
                    with marked_timer("testing", timing_raw, color="green"):
                        val_metrics = self._validate()
                        if is_last_step:
                            last_val_metrics = val_metrics
                    # Same visibility as Initial validation metrics: full dict to stdout/log (tee captures it).
                    if val_metrics:
                        pprint(f"Validation metrics (step={self.global_steps}): {val_metrics}")
                    metrics.update(val_metrics)

                # Check if the ESI (Elastic Server Instance)/training plan is close to expiration.
                esi_close_to_expiration = should_save_ckpt_esi(
                    max_steps_duration=self.max_steps_duration,
                    redundant_time=self.config.trainer.esi_redundant_time,
                )
                # Check if the conditions for saving a checkpoint are met.
                # The conditions include a mandatory condition (1) and
                # one of the following optional conditions (2/3/4):
                # 1. The save frequency is set to a positive value.
                # 2. It's the last training step.
                # 3. The current step number is a multiple of the save frequency.
                # 4. The ESI(Elastic Server Instance)/training plan is close to expiration.
                if self.config.trainer.save_freq > 0 and (
                    is_last_step or self.global_steps % self.config.trainer.save_freq == 0 or esi_close_to_expiration
                ):
                    if esi_close_to_expiration:
                        print("Force saving checkpoint: ESI instance expiration approaching.")
                    with marked_timer("save_checkpoint", timing_raw, color="green"):
                        self._save_checkpoint()

                with marked_timer("stop_profile", timing_raw):
                    next_step_profile = (
                        self.global_steps + 1 in self.config.global_profiler.steps
                        if self.config.global_profiler.steps is not None
                        else False
                    )
                    self._stop_profiling(
                        curr_step_profile and not next_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )
                    prev_step_profile = curr_step_profile
                    curr_step_profile = next_step_profile

                steps_duration = timing_raw["step"]
                self.max_steps_duration = max(self.max_steps_duration, steps_duration)

                # training metrics
                metrics.update(
                    {
                        "training/global_step": self.global_steps,
                        "training/epoch": epoch,
                    }
                )
                # collect metrics
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                # Note: mismatch metrics (KL, PPL, etc.) are collected at line 1179 after advantage computation

                # this is experimental and may be changed/removed in the future in favor of a general-purpose one
                sampler = getattr(self.train_dataloader, "sampler", None)
                if sampler is not None and isinstance(sampler, AbstractCurriculumSampler):
                    sampler.update(batch=batch)

                if self.flow_mcpo_enable:
                    required_flow_metrics = (
                        "flow_mcpo/scale_mean",
                        "flow_mcpo/meta_target_mean",
                        "actor/flow_mcpo_z_loss",
                    )
                    for metric_key in required_flow_metrics:
                        metrics[metric_key] = self._to_scalar_metric(metrics.get(metric_key, None))
                    print(
                        f"[Flow-MCPO][step {self.global_steps}] "
                        f"flow_mcpo/scale_mean:{metrics['flow_mcpo/scale_mean']} - "
                        f"flow_mcpo/meta_target_mean:{metrics['flow_mcpo/meta_target_mean']} - "
                        f"actor/flow_mcpo_z_loss:{metrics['actor/flow_mcpo_z_loss']}",
                        flush=True,
                    )
                if self.dmc_grpo_enable:
                    required_dmc_metrics = (
                        "dmc_grpo/score_mean",
                        "dmc_grpo/scale_mean",
                        "dmc_grpo/trans_score_mean",
                        "dmc_grpo/corr_scale_final_adv",
                    )
                    for metric_key in required_dmc_metrics:
                        metrics[metric_key] = self._to_scalar_metric(metrics.get(metric_key, None))
                    print(
                        f"[DMC-GRPO][step {self.global_steps}] "
                        f"dmc_grpo/score_mean:{metrics['dmc_grpo/score_mean']} - "
                        f"dmc_grpo/scale_mean:{metrics['dmc_grpo/scale_mean']} - "
                        f"dmc_grpo/trans_score_mean:{metrics['dmc_grpo/trans_score_mean']} - "
                        f"dmc_grpo/corr_scale_final_adv:{metrics['dmc_grpo/corr_scale_final_adv']}",
                        flush=True,
                    )
                if self.mdc_mcpo_enable or self.crc_enable:
                    # MDC-MCPO / CRC: print a compact snapshot (same metric keys; CRC sets crc_end_minibatch_cl).
                    required_mdc_metrics = (
                        "actor/mdc_mcpo_cl_loss",
                        "actor/mdc_mcpo_cl_coef",
                        "actor/mdc_mcpo_cl_anchors",
                        "actor/mdc_mcpo_pos_ratio",
                        "actor/mdc_mcpo_logit_same_prompt_pos_mean",
                        "actor/mdc_mcpo_logit_same_domain_diff_prompt_mean",
                        "actor/mdc_mcpo_logit_cross_pos_mean",
                        "actor/mdc_mcpo_logit_cross_neg_mean",
                        "actor/mdc_mcpo_logit_cross_margin_mean",
                        "actor/mdc_mcpo_cnt_intra_pos_per_anchor",
                        "actor/mdc_mcpo_cnt_inter_pos_per_anchor",
                        "actor/mdc_mcpo_cnt_cross_pos_per_anchor",
                        "actor/mdc_mcpo_cnt_cross_neg_per_anchor",
                        "actor/mdc_mcpo_cross_pos_weight_mean",
                        "actor/mdc_mcpo_cross_attr_loss",
                        "actor/mdc_mcpo_cross_sep_loss",
                        "actor/mdc_mcpo_L_intra_mean",
                        "actor/mdc_mcpo_L_inter_mean",
                        "actor/mdc_mcpo_pool_rollout_repr",
                        "actor/mdc_mcpo_cl_warmup_active",
                        "actor/mdc_mcpo_cl_warmup_done",
                        "actor/crc_end_minibatch_cl",
                    )
                    for metric_key in required_mdc_metrics:
                        metrics[metric_key] = self._to_scalar_metric(metrics.get(metric_key, None))
                    _tag = "[CRC]" if self.crc_enable else "[MDC-MCPO]"
                    print(
                        f"{_tag}[step {self.global_steps}] "
                        f"cl_loss:{metrics.get('actor/mdc_mcpo_cl_loss', 0.0)} - "
                        f"alpha_cl:{metrics.get('actor/mdc_mcpo_cl_coef', 0.0)} - "
                        f"anchors:{metrics.get('actor/mdc_mcpo_cl_anchors', 0.0)} - "
                        f"pos_ratio:{metrics.get('actor/mdc_mcpo_pos_ratio', 0.0)} - "
                        f"L_intra/inter:{metrics.get('actor/mdc_mcpo_L_intra_mean', 0.0)}/"
                        f"{metrics.get('actor/mdc_mcpo_L_inter_mean', 0.0)} - "
                        f"logit(sp/sd/xp/xn/mrg):"
                        f"{metrics.get('actor/mdc_mcpo_logit_same_prompt_pos_mean', 0.0)}/"
                        f"{metrics.get('actor/mdc_mcpo_logit_same_domain_diff_prompt_mean', 0.0)}/"
                        f"{metrics.get('actor/mdc_mcpo_logit_cross_pos_mean', 0.0)}/"
                        f"{metrics.get('actor/mdc_mcpo_logit_cross_neg_mean', 0.0)}/"
                        f"{metrics.get('actor/mdc_mcpo_logit_cross_margin_mean', 0.0)} - "
                        f"cnt(sp/sd/xp/xn):"
                        f"{metrics.get('actor/mdc_mcpo_cnt_intra_pos_per_anchor', 0.0)}/"
                        f"{metrics.get('actor/mdc_mcpo_cnt_inter_pos_per_anchor', 0.0)}/"
                        f"{metrics.get('actor/mdc_mcpo_cnt_cross_pos_per_anchor', 0.0)}/"
                        f"{metrics.get('actor/mdc_mcpo_cnt_cross_neg_per_anchor', 0.0)} - "
                        f"w_cross_pos:{metrics.get('actor/mdc_mcpo_cross_pos_weight_mean', 0.0)} - "
                        f"L_cross(attr/sep):{metrics.get('actor/mdc_mcpo_cross_attr_loss', 0.0)}/"
                        f"{metrics.get('actor/mdc_mcpo_cross_sep_loss', 0.0)} - "
                        f"cl_wu:{metrics.get('actor/mdc_mcpo_cl_warmup_active', 0.0)}/"
                        f"{metrics.get('actor/mdc_mcpo_cl_warmup_done', 0.0)} - "
                        f"pool_rollout_repr:{metrics.get('actor/mdc_mcpo_pool_rollout_repr', 0.0)} - "
                        f"crc_end_mb:{metrics.get('actor/crc_end_minibatch_cl', 0.0)}",
                        flush=True,
                    )

                # TODO: make a canonical logger that supports various backend
                logger.log(data=metrics, step=self.global_steps)

                progress_bar.update(1)
                self.global_steps += 1

                if (
                    hasattr(self.config.actor_rollout_ref.actor, "profiler")
                    and self.config.actor_rollout_ref.actor.profiler.tool == "torch_memory"
                ):
                    self.actor_rollout_wg.dump_memory_snapshot(
                        tag=f"post_update_step{self.global_steps}", sub_dir=f"step{self.global_steps}"
                    )

                if is_last_step:
                    if hasattr(self.actor_rollout_wg, "async_calls_finalize_fn_exec"):
                        self.actor_rollout_wg.async_calls_finalize_fn_exec(blocking=True)
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return

                # this is experimental and may be changed/removed in the future
                # in favor of a general-purpose data buffer pool
                if hasattr(self.train_dataset, "on_batch_end"):
                    # The dataset may be changed after each training batch
                    self.train_dataset.on_batch_end(batch=batch)
