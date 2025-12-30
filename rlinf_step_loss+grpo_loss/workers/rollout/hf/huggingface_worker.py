# Copyright 2025 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import gc

import torch
from omegaconf import DictConfig, OmegaConf, open_dict
from tqdm import tqdm

from rlinf.data.io_struct import EmbodiedRolloutResult
from rlinf.models import get_model, get_vla_model_config_and_processor
from rlinf.scheduler import Cluster, Worker
from rlinf.utils.metric_utils import compute_split_num
from rlinf.utils.placement import HybridComponentPlacement


class MultiStepRolloutWorker(Worker):
    def __init__(self, cfg: DictConfig):
        Worker.__init__(self)

        self.cfg = cfg
        self._env_group_name = cfg.env.group_name
        self._actor_group_name = cfg.actor.group_name
        self.device = torch.cuda.current_device()

        self._obs_queue_name = cfg.env.channel.queue_name
        self._action_queue_name = cfg.rollout.channel.queue_name
        self._replay_buffer_name = cfg.actor.channel.queue_name
        self.stage_num = cfg.rollout.pipeline_stage_num

        self._component_placement = HybridComponentPlacement(cfg, Cluster())
        self.channel = self.connect_channel(cfg.rollout.channel.name)

    def init_worker(self):
        # NOTE:
        # because pi series have some different dtype params, we can not call `to`
        # after get_model, here we simply change actor.model.precision to rollout.precision
        # and after get_model we change it back. THIS CODE SHOULD BE REFACTORED SOON.
        with open_dict(self.cfg):
            original_precision = self.cfg.actor.model.precision
            self.cfg.actor.model.precision = self.cfg.rollout.precision
        self.hf_model = get_model(self.cfg.rollout.model_dir, self.cfg.actor.model)
        with open_dict(self.cfg):
            self.cfg.actor.model.precision = original_precision

        if self.cfg.actor.model.model_name in ["openvla", "openvla_oft","hrc"]:
            model_config, input_processor = get_vla_model_config_and_processor(
                self.cfg.actor
            )
            self.hf_model.setup_config_and_processor(
                model_config, self.cfg, input_processor
            )

        self.hf_model.eval()

        self.setup_sample_params()
        if self.cfg.rollout.get("enable_offload", False):
            self.offload_model()

    def setup_sample_params(self):
        # length parameters for rollout
        self._length_params = OmegaConf.to_container(
            self.cfg.algorithm.length_params, resolve=True
        )
        # sampling parameters for rollout
        self._sampling_params = OmegaConf.to_container(
            self.cfg.algorithm.sampling_params, resolve=True
        )
        self._train_sampling_params = {
            "temperature": self._sampling_params["temperature_train"],
            "top_k": self._sampling_params["top_k"],
            "top_p": self._sampling_params["top_p"],
            "max_new_tokens": self._length_params["max_new_token"],
            "use_cache": True,
        }

        self._eval_sampling_params = {
            "temperature": self._sampling_params["temperature_eval"],
            "top_k": self._sampling_params["top_k"],
            "top_p": self._sampling_params["top_p"],
            "max_new_tokens": self._length_params["max_new_token"],
        }

    def predict(self, env_obs, do_sample=True, mode="train"):
        kwargs = (
            self._train_sampling_params
            if mode == "train"
            else self._eval_sampling_params
        )
        kwargs["do_sample"] = do_sample

        if self.cfg.actor.model.model_name in ["openpi", "mlp_policy", "gr00t"]:
            kwargs = {"mode": mode}

        with torch.no_grad():
            actions, result = self.hf_model.predict_action_batch(
                env_obs=env_obs,
                **kwargs,
            )

        return actions, result

    def update_env_output(self, i, env_output):
        # first step for env_batch
        if env_output["rewards"] is None:
            self.buffer_list[i].dones.append(env_output["dones"].contiguous().cpu())
            return

        self.buffer_list[i].rewards.append(env_output["rewards"].cpu().contiguous())
        self.buffer_list[i].dones.append(env_output["dones"].bool().cpu().contiguous())
        step_rewards = []
        batch_size = env_output["rewards"].shape[0]
        chunk_size = env_output["rewards"].shape[1]
        sss = env_output["rewards"].shape
        eee = env_output["rewards"]
        print(f"||||||||| env_output: {eee}")
        print(f"||||||||| env_output_rewards: {sss}")
        print(f"||||||||| batch_size: {batch_size}")
        print(f"||||||||| env_output: {len(env_output)}")
        for b in range(batch_size):
            obs_dict = {k: v[b] if isinstance(v, torch.Tensor) else v for k, v in env_output.items()}
            # print(f"||||||||| obs_dict: {obs_dict.keys()}")
            # print(f"||||||||| obs_dict: {len(obs_dict)}")
            # Add pre-computed 2D end-effector position from env_output
            if "robot0_eef_pos_2d" in env_output and env_output["robot0_eef_pos_2d"] is not None:
                eef_2d = env_output["robot0_eef_pos_2d"][b]
                obs_dict["robot0_eef_pos_2d"] = tuple(eef_2d.cpu().numpy()) if isinstance(eef_2d, torch.Tensor) else eef_2d
            
            step_reward = self.hf_model.compute_dense_reward(
                observation=obs_dict,
            )
            step_rewards.append(step_reward)
            print(f"||||||||| step_reward: {step_reward}")
        print(f"||||||||| step_rewards: {len(step_rewards)}")
        step_rewards = torch.tensor(step_rewards, dtype=torch.float32)
        step_rewards = step_rewards.unsqueeze(1).repeat(1, chunk_size)
        print(f"||||||||| step_rewards reshape shape: {step_rewards.shape}")
        self.buffer_list[i].step_rewards.append(step_rewards)

        if env_output["dones"].any() and self.cfg.actor.model.model_name == "hrc":
            dones = env_output["dones"]
            batch_size = dones.shape[0]
            
            # Check which environments ended (last chunk step)
            if dones.dim() == 2:  # [batch_size, chunk_size]
                episode_ended = dones[:, -1]  # [batch_size]
            else:
                episode_ended = dones
            
            # Record subgoal_step_count for ended episodes and reset model counter
            for b in range(batch_size):
                if isinstance(episode_ended, torch.Tensor) and episode_ended[b] or (not isinstance(episode_ended, torch.Tensor) and episode_ended):
                    # Save current subgoal_step_count before reset
                    if hasattr(self.hf_model, 'subgoal_step_count'):
                        # All envs share same subgoal, so use model's count
                        self.subgoal_counts[i][b] = self.hf_model.subgoal_step_count
                        # Reset model counter for next episode (only reset once per batch)
                        if b == 0:
                            self.hf_model.reset_subgoal_state()
                            
        # Note: currently this is not correct for chunk-size>1 with partial reset
        if env_output["dones"].any() and self.cfg.env.train.auto_reset:
            if hasattr(self.hf_model, "value_head"):
                dones = env_output["dones"]

                final_obs = env_output["final_obs"]
                with torch.no_grad():
                    actions, result = self.predict(final_obs)
                    if "prev_values" in result:
                        _final_values = result["prev_values"]
                    else:
                        _final_values = torch.zeros_like(actions[:, 0])
                final_values = torch.zeros_like(_final_values[:, 0])  # [bsz, ]
                last_step_dones = dones[:, -1]  # [bsz, ]

                final_values[last_step_dones] = _final_values[:, 0][last_step_dones]

                self.buffer_list[i].rewards[-1][:, -1] += (
                    self.cfg.algorithm.gamma * final_values.cpu()
                )

    def generate(self):
        if self.cfg.rollout.get("enable_offload", False):
            self.reload_model()
        self.buffer_list = [EmbodiedRolloutResult() for _ in range(self.stage_num)]
        self.subgoal_counts = {i: {} for i in range(self.stage_num)}
        for epoch_idx in tqdm(
            range(self.cfg.algorithm.rollout_epoch),
            desc="Generating Rollout Epochs",
            disable=(self._rank != 0),
        ):
            if epoch_idx > 0:
                self.subgoal_counts = {i: {} for i in range(self.stage_num)}
                # Reset model subgoal state if HRC model
                if self.cfg.actor.model.model_name == "hrc" and hasattr(self.hf_model, 'reset_subgoal_state'):
                    self.hf_model.reset_subgoal_state()
            for _ in range(self.cfg.algorithm.n_chunk_steps):
                for i in range(self.stage_num):
                    env_output = self.recv_env_output()
                    self.update_env_output(i, env_output)
                    actions, result = self.predict(env_output["obs"])

                    self.buffer_list[i].append_result(result)

                    if hasattr(self.hf_model, 'subgoal_step_count') and self.cfg.actor.model.model_name == "hrc":
                        batch_size = env_output["rewards"].shape[0] if env_output.get("rewards") is not None else 1
                        # Update subgoal_step_count for all environments (they share the same subgoal)
                        current_count = self.hf_model.subgoal_step_count
                        for b in range(batch_size):
                            self.subgoal_counts[i][b] = current_count

                    self.send_chunk_actions(actions)

            for i in range(self.stage_num):
                env_output = self.recv_env_output()
                self.update_env_output(i, env_output)
                actions, result = self.predict(env_output["obs"])
                if "prev_values" in result:
                    self.buffer_list[i].prev_values.append(
                        result["prev_values"].cpu().contiguous()
                    )

        for i in range(self.stage_num):
            self.send_rollout_batch(i)

        if self.cfg.rollout.get("enable_offload", False):
            self.offload_model()

    def evaluate(self):
        if self.cfg.rollout.get("enable_offload", False):
            self.reload_model()

        for _ in range(self.cfg.algorithm.n_eval_chunk_steps):
            for _ in range(self.stage_num):
                env_output = self.recv_env_output()
                actions, _ = self.predict(env_output["obs"], mode="eval")
                self.send_chunk_actions(actions)

        if self.cfg.rollout.get("enable_offload", False):
            self.offload_model()

    def offload_model(self):
        self.hf_model = self.hf_model.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()

    def reload_model(self):
        self.hf_model = self.hf_model.to(self.device)

    def sync_model_from_actor(self):
        param_state_dict = self.recv(self._actor_group_name, src_rank=self._rank)

        self.hf_model.load_state_dict(param_state_dict)
        del param_state_dict
        gc.collect()
        torch.cuda.empty_cache()

    def recv_env_output(self):
        env_output = self.channel.get(
            key=f"{self._obs_queue_name}_{self._rank}",
        )
        return env_output

    def send_chunk_actions(self, chunk_actions):
        self.channel.put(
            item=chunk_actions,
            key=f"{self._action_queue_name}_{self._rank}",
        )

    def send_rollout_batch(self, stage_id):
        # send rollout_batch to actor
        send_num = self._component_placement.get_world_size("rollout") * self.stage_num
        recv_num = self._component_placement.get_world_size("actor")
        split_num = compute_split_num(recv_num, send_num)
        splited_rollout_result = self.buffer_list[stage_id].to_splited_dict(split_num)
        for i in range(split_num):
            self.channel.put(
                item=splited_rollout_result[i],
                key=self._replay_buffer_name,
            )

    def set_global_step(self, global_step):
        if hasattr(self.hf_model, "set_global_step"):
            self.hf_model.set_global_step(global_step)
