#!/usr/bin/env python3
"""DAPO + Gradient-MCPO training entrypoint built on top of VERL.

Enhancements over bare recipe.dapo.main_dapo:
  1. Preserves `mcpo_old_policy_entropy` in `compute_kl_related_metrics` when
     `gradient_mcpo_enable=True` and `gradient_mcpo_entropy_source='old_policy'`.
  2. Attaches `batch.meta_info['global_steps']` & `temperature` before `update_actor`
     so MCPO hidden probes, case logs, and source-bank age work identically to RayPPOTrainer.
  3. Disables `overlong_buffer` penalty on `val_reward_fn` so held-out benchmark
     accuracy (including AIME24/25 avg@16) is pure unpenalized exact correctness.
"""
import os
import socket
import hydra
import ray
from omegaconf import OmegaConf, open_dict

from verl import DataProto
from verl.trainer.constants_ppo import get_ppo_ray_runtime_env
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.ray_trainer import ResourcePoolManager, Role, compute_response_mask
from verl.trainer.ppo.reward import load_reward_manager
from verl.utils.device import auto_set_device, is_cuda_available
from verl.utils.profiler import marked_timer
from recipe.dapo.dapo_ray_trainer import RayDAPOTrainer


class MCPORayDAPOTrainer(RayDAPOTrainer):
    def compute_kl_related_metrics(self, batch: DataProto, metrics: dict, timing_raw: dict):
        batch.batch["response_mask"] = compute_response_mask(batch)

        with marked_timer("old_log_prob", timing_raw, "blue"):
            old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
            entropys = old_log_prob.batch["entropys"]
            response_masks = batch.batch["response_mask"]
            actor_cfg = self.config.actor_rollout_ref.actor
            entropy_agg = agg_loss(
                loss_mat=entropys,
                loss_mask=response_masks,
                loss_agg_mode=actor_cfg.loss_agg_mode,
            )
            metrics.update({"actor/entropy": entropy_agg.detach().item()})
            old_log_prob.batch.pop("entropys")
            policy_loss = actor_cfg.policy_loss
            if (
                policy_loss.get("gradient_mcpo_enable", False)
                and policy_loss.get("gradient_mcpo_entropy_source") == "old_policy"
            ):
                old_log_prob.batch["mcpo_old_policy_entropy"] = entropys
            batch = batch.union(old_log_prob)

        if self.use_reference_policy:
            with marked_timer("ref", timing_raw, "olive"):
                if not self.ref_in_actor:
                    ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                else:
                    ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(batch)
                batch = batch.union(ref_log_prob)

        # Ensure dp_actor receives exact global_steps & temperature (matches RayPPOTrainer._update_actor)
        batch.meta_info["global_steps"] = self.global_steps
        batch.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
        batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
        return batch


def _resolve_dapo_config_dir() -> str:
    verl_root = os.environ.get("VERL_ROOT")
    if verl_root:
        cand = os.path.join(verl_root, "recipe", "dapo", "config")
        if os.path.isdir(cand):
            return cand
    import recipe.dapo as dapo_pkg
    return os.path.join(os.path.dirname(os.path.abspath(dapo_pkg.__file__)), "config")


@hydra.main(
    config_path=_resolve_dapo_config_dir(),
    config_name="dapo_trainer",
    version_base=None,
)
def main(config):
    auto_set_device(config)
    run_ppo(config)


def run_ppo(config) -> None:
    if not ray.is_initialized():
        default_runtime_env = get_ppo_ray_runtime_env()
        ray_init_kwargs = config.ray_kwargs.get("ray_init", {})
        runtime_env_kwargs = ray_init_kwargs.get("runtime_env", {})
        runtime_env = OmegaConf.merge(default_runtime_env, runtime_env_kwargs)
        ray_init_kwargs = OmegaConf.create({**ray_init_kwargs, "runtime_env": runtime_env})
        print(f"ray init kwargs: {ray_init_kwargs}", flush=True)
        ray.init(**OmegaConf.to_container(ray_init_kwargs))

    try:
        runner = TaskRunner.remote()
        ray.get(runner.run.remote(config))
    finally:
        if ray.is_initialized():
            ray.shutdown()


@ray.remote(num_cpus=1)
class TaskRunner:
    def run(self, config):
        from pprint import pprint
        from verl.single_controller.ray import RayWorkerGroup
        from verl.utils import hf_processor, hf_tokenizer
        from verl.utils.fs import copy_to_local

        print(f"TaskRunner hostname: {socket.gethostname()}, PID: {os.getpid()}", flush=True)
        OmegaConf.resolve(config)
        pprint(OmegaConf.to_container(config, resolve=True))

        local_path = copy_to_local(config.actor_rollout_ref.model.path)
        trust_remote_code = config.data.get("trust_remote_code", False)
        tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        processor = hf_processor(local_path, trust_remote_code=trust_remote_code, use_fast=True)

        if config.actor_rollout_ref.actor.strategy in {"fsdp", "fsdp2"}:
            assert config.critic.strategy in {"fsdp", "fsdp2"}
            from verl.workers.fsdp_workers import AsyncActorRolloutRefWorker, CriticWorker
            ray_worker_group_cls = RayWorkerGroup
        else:
            raise NotImplementedError(f"Unsupported strategy: {config.actor_rollout_ref.actor.strategy}")

        role_worker_mapping = {
            Role.ActorRollout: ray.remote(AsyncActorRolloutRefWorker),
            Role.Critic: ray.remote(CriticWorker),
        }
        global_pool_id = "global_pool"
        resource_pool_spec = {
            global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
        }
        mapping = {
            Role.ActorRollout: global_pool_id,
            Role.Critic: global_pool_id,
        }

        if config.reward_model.enable:
            from verl.workers.fsdp_workers import RewardModelWorker
            role_worker_mapping[Role.RewardModel] = ray.remote(RewardModelWorker)
            mapping[Role.RewardModel] = global_pool_id

        if config.algorithm.use_kl_in_reward or config.actor_rollout_ref.actor.use_kl_loss:
            role_worker_mapping[Role.RefPolicy] = ray.remote(AsyncActorRolloutRefWorker)
            mapping[Role.RefPolicy] = global_pool_id

        reward_fn = load_reward_manager(
            config,
            tokenizer,
            0,
            max_resp_len=config.data.max_response_length,
            overlong_buffer_cfg=config.reward_model.overlong_buffer,
        )
        # Pure unpenalized validation accuracy (no overlong buffer shaping during val!)
        val_overlong_cfg = OmegaConf.create({"enable": False, "len": 0, "penalty_factor": 0.0, "log": False})
        val_reward_fn = load_reward_manager(
            config,
            tokenizer,
            1,
            max_resp_len=config.data.max_response_length,
            overlong_buffer_cfg=val_overlong_cfg,
        )
        resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)

        trainer = MCPORayDAPOTrainer(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            role_worker_mapping=role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=ray_worker_group_cls,
            reward_fn=reward_fn,
            val_reward_fn=val_reward_fn,
        )
        val_n_by_ds = None
        if "n_by_data_source" in config.actor_rollout_ref.rollout.val_kwargs:
            val_n_by_ds = OmegaConf.to_container(config.actor_rollout_ref.rollout.val_kwargs.n_by_data_source, resolve=True)
            with open_dict(config.actor_rollout_ref.rollout.val_kwargs):
                del config.actor_rollout_ref.rollout.val_kwargs["n_by_data_source"]
        trainer.init_workers()
        if val_n_by_ds is not None:
            with open_dict(trainer.config.actor_rollout_ref.rollout.val_kwargs):
                trainer.config.actor_rollout_ref.rollout.val_kwargs["n_by_data_source"] = OmegaConf.create(val_n_by_ds)
            print(f"[MCPO-DAPO] Restored val_kwargs.n_by_data_source={val_n_by_ds}", flush=True)
        trainer.fit()


if __name__ == "__main__":
    main()
