"""Deep Reinforcement Learning scheduling policy and relational feature extractor.

Wraps a trained ``sb3_contrib.MaskablePPO`` model behind the shared
``BasePolicy`` interface so it plugs directly into ``evaluate_policy()``,
``run_baselines.py``, and the Streamlit dashboard alongside the heuristic
baselines.

Also defines ``PairwiseSchedulerExtractor``, a custom SB3
``BaseFeaturesExtractor`` that computes explicit pairwise compatibility,
relative-runtime, and wait/TTC features for every ``(job_slot, machine)`` pair
purely from the standard normalized ``ClusterEnv`` observation dictionary and
static ``machine_types``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from agents.base_policy import BasePolicy
from sim_env.cluster_env import MAX_QUEUE_OBSERVE
from sim_env.constants import JOB_TYPE_EMPTY, MACHINE_CPU, MACHINE_GPU
from utils.wrappers import NormalizeObs

DEFAULT_MODEL_PATH = Path("models/maskable_ppo_scheduler.zip")

try:
    import torch as th
    import torch.nn as nn
    from gymnasium import spaces
    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

    _HAS_TORCH_SB3 = True
except ImportError:
    _HAS_TORCH_SB3 = False


if _HAS_TORCH_SB3:

    class PairwiseSchedulerExtractor(BaseFeaturesExtractor):
        """Relational feature extractor for heterogeneous cluster job scheduling.

        Computes explicit features for every ``(job_slot, machine)`` pair from
        the normalized ``ClusterEnv`` observation dictionary and static
        ``machine_types``, encodes every pair through a weight-shared MLP, and
        combines per-pair embeddings with masked global summaries:

        Per-pair features (12 dims per ``(j, m)`` pair):
        1. ``job_exists``: slot ``j`` holds a waiting job.
        2. ``is_idle``: machine ``m`` is currently idle.
        3. ``is_valid``: ``job_exists * is_idle``.
        4. ``is_match``: job ``j`` prefers machine ``m``'s hardware type.
        5. ``is_misalloc``: GPU-heavy job ``j`` paired with a CPU machine ``m``.
        6. ``is_wasted_gpu``: CPU-heavy job ``j`` paired with a GPU machine ``m``.
        7. ``exec_time``: normalized nominal execution time of job ``j``.
        8. ``wait_time``: normalized waiting time of job ``j``.
        9. ``machine_ttc``: normalized remaining time on machine ``m``.
        10. ``min_pref_ttc``: earliest remaining time among machines matching job ``j``'s type.
        11. ``is_shortest_same_type``: 1 if job ``j`` is the shortest visible job of its type.
        12. ``exec_excess_same_type``: ``exec_time[j] - min_exec_same_type`` (relative length).

        Because the pair MLP shares weights across all ``K * M`` pairs, rules
        such as avoiding GPU-on-CPU misallocation or preferring shorter matching
        jobs generalize immediately across all queue slots and machines.
        """

        PAIR_FEATURE_DIM = 12

        def __init__(
            self,
            observation_space: spaces.Dict,
            machine_types: Sequence[int],
            pair_hidden_dim: int = 32,
            pair_embed_dim: int = 4,
        ) -> None:
            n_machines = int(observation_space["machine_busy"].shape[0])
            n_jobs = int(observation_space["job_exec_time"].shape[0])
            if len(machine_types) != n_machines:
                raise ValueError(
                    f"len(machine_types)={len(machine_types)} must match "
                    f"observation_space n_machines={n_machines}."
                )

            # Output layout:
            # - per-pair embeddings: (n_jobs * n_machines * pair_embed_dim)
            # - masked max + mean pool over valid pairs: (2 * pair_hidden_dim)
            # - global cluster state & summary stats: (2 * n_machines + 9)
            global_dim = 2 * n_machines + 9
            features_dim = (
                n_jobs * n_machines * pair_embed_dim
                + 2 * pair_hidden_dim
                + global_dim
            )
            super().__init__(observation_space, features_dim=features_dim)

            self.n_jobs = n_jobs
            self.n_machines = n_machines
            self.pair_hidden_dim = pair_hidden_dim
            self.pair_embed_dim = pair_embed_dim

            m_types = th.tensor([int(t) for t in machine_types], dtype=th.long)
            self.register_buffer("is_cpu_machine", (m_types == MACHINE_CPU).float())
            self.register_buffer("is_gpu_machine", (m_types == MACHINE_GPU).float())

            self.pair_encoder = nn.Sequential(
                nn.Linear(self.PAIR_FEATURE_DIM, pair_hidden_dim),
                nn.ReLU(),
                nn.Linear(pair_hidden_dim, pair_hidden_dim),
                nn.ReLU(),
            )
            self.pair_proj = nn.Sequential(
                nn.Linear(pair_hidden_dim, pair_embed_dim),
                nn.ReLU(),
            )

        def forward(self, observations: dict[str, th.Tensor]) -> th.Tensor:
            machine_busy = observations["machine_busy"].float()  # (B, M)
            machine_ttc = observations["machine_time_to_completion"].float()  # (B, M)
            job_exec = observations["job_exec_time"].float()  # (B, K)
            job_type = observations["job_type"].float()  # (B, K) in {0.0, 0.5, 1.0}
            job_wait = observations["job_wait_time"].float()  # (B, K)
            queue_len = observations["queue_length"].float()  # (B, 1)

            batch_size = machine_busy.shape[0]
            k = self.n_jobs
            m = self.n_machines

            # Decode normalized job_type ({0.0: empty, 0.5: CPU-heavy, 1.0: GPU-heavy}).
            job_exists = (job_type > 0.25).float()  # (B, K)
            is_cpu_job = ((job_type > 0.25) & (job_type < 0.75)).float()  # (B, K)
            is_gpu_job = (job_type >= 0.75).float()  # (B, K)

            is_idle = 1.0 - machine_busy  # (B, M)
            cpu_m = self.is_cpu_machine.unsqueeze(0)  # (1, M)
            gpu_m = self.is_gpu_machine.unsqueeze(0)  # (1, M)

            # Earliest time a CPU / GPU becomes free (1.0 if that hardware type does not exist).
            has_cpu = bool(self.is_cpu_machine.sum().item() > 0)
            has_gpu = bool(self.is_gpu_machine.sum().item() > 0)
            if has_cpu:
                cpu_ttc_masked = machine_ttc.masked_fill(cpu_m < 0.5, 2.0)
                min_cpu_ttc = cpu_ttc_masked.min(dim=1, keepdim=True).values.clamp(0.0, 1.0)
            else:
                min_cpu_ttc = th.ones((batch_size, 1), device=machine_ttc.device)
            if has_gpu:
                gpu_ttc_masked = machine_ttc.masked_fill(gpu_m < 0.5, 2.0)
                min_gpu_ttc = gpu_ttc_masked.min(dim=1, keepdim=True).values.clamp(0.0, 1.0)
            else:
                min_gpu_ttc = th.ones((batch_size, 1), device=machine_ttc.device)

            # Shortest visible execution time per job type (for SJF / Greedy relational cues).
            cpu_exec_masked = job_exec.masked_fill(is_cpu_job < 0.5, 2.0)
            min_cpu_exec = cpu_exec_masked.min(dim=1, keepdim=True).values
            gpu_exec_masked = job_exec.masked_fill(is_gpu_job < 0.5, 2.0)
            min_gpu_exec = gpu_exec_masked.min(dim=1, keepdim=True).values

            min_same_exec = is_cpu_job * min_cpu_exec + is_gpu_job * min_gpu_exec
            exec_excess = ((job_exec - min_same_exec) * job_exists).clamp(0.0, 1.0)
            is_shortest_same_type = (
                (job_exists > 0.5) & (job_exec <= min_same_exec + 1e-6)
            ).float()

            # Preferred-hardware earliest availability for each job slot.
            min_pref_ttc = (
                is_cpu_job * min_cpu_ttc + is_gpu_job * min_gpu_ttc
            ) * job_exists  # (B, K)

            # Expand to pairwise grid (B, K, M).
            job_exists_km = job_exists.unsqueeze(2).expand(batch_size, k, m)
            is_idle_km = is_idle.unsqueeze(1).expand(batch_size, k, m)
            is_valid_km = job_exists_km * is_idle_km

            is_cpu_j_km = is_cpu_job.unsqueeze(2)
            is_gpu_j_km = is_gpu_job.unsqueeze(2)
            cpu_m_km = cpu_m.unsqueeze(1)
            gpu_m_km = gpu_m.unsqueeze(1)

            is_match_km = (is_cpu_j_km * cpu_m_km + is_gpu_j_km * gpu_m_km).expand(
                batch_size, k, m
            )
            is_misalloc_km = (is_gpu_j_km * cpu_m_km).expand(batch_size, k, m)
            is_wasted_gpu_km = (is_cpu_j_km * gpu_m_km).expand(batch_size, k, m)

            exec_km = job_exec.unsqueeze(2).expand(batch_size, k, m)
            wait_km = job_wait.unsqueeze(2).expand(batch_size, k, m)
            ttc_km = machine_ttc.unsqueeze(1).expand(batch_size, k, m)
            min_pref_ttc_km = min_pref_ttc.unsqueeze(2).expand(batch_size, k, m)
            shortest_km = is_shortest_same_type.unsqueeze(2).expand(batch_size, k, m)
            excess_km = exec_excess.unsqueeze(2).expand(batch_size, k, m)

            pair_feats = th.stack(
                [
                    job_exists_km,
                    is_idle_km,
                    is_valid_km,
                    is_match_km,
                    is_misalloc_km,
                    is_wasted_gpu_km,
                    exec_km,
                    wait_km,
                    ttc_km,
                    min_pref_ttc_km,
                    shortest_km,
                    excess_km,
                ],
                dim=-1,
            )  # (B, K, M, 12)

            # Shared-weight relational encoding across all K * M pairs.
            pair_hidden = self.pair_encoder(pair_feats)  # (B, K, M, pair_hidden_dim)
            pair_embeds = self.pair_proj(pair_hidden).reshape(batch_size, -1)  # (B, K*M*embed)

            # Permutation-invariant pooled summaries over currently valid (job, machine) pairs.
            valid_flat = is_valid_km.reshape(batch_size, k * m, 1)  # (B, K*M, 1)
            hidden_flat = pair_hidden.reshape(batch_size, k * m, self.pair_hidden_dim)
            valid_count = valid_flat.sum(dim=1).clamp(min=1.0)
            has_any_valid = (valid_flat.sum(dim=1) > 0.5).float()  # (B, 1)

            mean_pool = (hidden_flat * valid_flat).sum(dim=1) / valid_count
            max_pool = (
                hidden_flat.masked_fill(valid_flat < 0.5, -1e9).max(dim=1).values
                * has_any_valid
            )

            # Compact global cluster summary (2*M + 9 dims).
            idle_cpu_frac = (is_idle * cpu_m).sum(dim=1, keepdim=True) / max(
                1.0, float(self.is_cpu_machine.sum().item())
            )
            idle_gpu_frac = (is_idle * gpu_m).sum(dim=1, keepdim=True) / max(
                1.0, float(self.is_gpu_machine.sum().item())
            )
            cpu_job_frac = is_cpu_job.sum(dim=1, keepdim=True) / float(k)
            gpu_job_frac = is_gpu_job.sum(dim=1, keepdim=True) / float(k)
            any_valid_match = (
                (is_valid_km * is_match_km).reshape(batch_size, -1).max(dim=1, keepdim=True).values
            )

            global_feats = th.cat(
                [
                    machine_busy,
                    machine_ttc,
                    queue_len,
                    min_cpu_ttc,
                    min_gpu_ttc,
                    idle_cpu_frac,
                    idle_gpu_frac,
                    cpu_job_frac,
                    gpu_job_frac,
                    has_any_valid,
                    any_valid_match,
                ],
                dim=1,
            )

            return th.cat([pair_embeds, max_pool, mean_pool, global_feats], dim=1)

else:
    PairwiseSchedulerExtractor = None


def _load_maskable_ppo(model_path: Path) -> Any:
    """Import ``MaskablePPO`` lazily and load a saved checkpoint from disk."""
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained MaskablePPO model not found at '{model_path}'. "
            "Train one first with: python train_rl.py"
        )

    try:
        from sb3_contrib import MaskablePPO
    except ImportError as exc:
        raise ImportError(
            "sb3-contrib and stable-baselines3 are required to load an RL model. "
            "Install them with: pip install -r requirements.txt"
        ) from exc

    return MaskablePPO.load(str(model_path))


class RLAgentPolicy(BasePolicy):
    """Scheduling policy powered by a trained MaskablePPO agent.

    At every step:
    1. Normalizes the raw ``ClusterEnv`` observation into ``[0, 1]`` using the
       exact scaling bounds from ``utils.wrappers.NormalizeObs``.
    2. Extracts the boolean action mask from ``info["action_mask"]`` when
       provided, or computes the identical fallback mask directly from ``obs``.
    3. Calls ``model.predict(norm_obs, action_masks=mask, deterministic=...)``.
    """

    name = "MaskablePPO"

    def __init__(
        self,
        env,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        verbose: bool = False,
        deterministic: bool = True,
        model: Any | None = None,
    ) -> None:
        base_env = env.unwrapped
        super().__init__(base_env, verbose=verbose)
        self.model_path = Path(model_path)
        self.deterministic = bool(deterministic)
        self._normalizer = NormalizeObs(base_env)
        self.model = model if model is not None else _load_maskable_ppo(self.model_path)
        self._model_n_machines = self._infer_model_n_machines()

    def _infer_model_n_machines(self) -> int:
        """Number of machines expected by the loaded model's observation space."""
        obs_space = getattr(self.model, "observation_space", None)
        if obs_space is not None and hasattr(obs_space, "spaces"):
            busy_space = obs_space.spaces.get("machine_busy")
            if busy_space is not None and busy_space.shape:
                return int(busy_space.shape[0])
        return self.n_machines

    def _normalize_obs(self, obs: dict) -> dict[str, np.ndarray]:
        """Scale observation values to [0, 1] using the same bounds as NormalizeObs."""
        return self._normalizer.observation(obs)

    def _fallback_action_mask(self, obs: dict) -> np.ndarray:
        """Build the boolean action mask from ``obs`` alone (matches ClusterEnv.action_masks)."""
        mask = np.zeros(self.wait_action + 1, dtype=bool)
        free = np.asarray(obs["machine_busy"]) == 0
        for job_index in self._visible_jobs(obs):
            start = job_index * self.n_machines
            mask[start : start + self.n_machines] = free
        mask[self.wait_action] = True
        return mask

    def _extract_action_mask(self, obs: dict, info: dict | None = None) -> np.ndarray:
        """Use ``info['action_mask']`` if present, otherwise derive it from ``obs``."""
        if info is not None and info.get("action_mask") is not None:
            return np.asarray(info["action_mask"], dtype=bool)
        return self._fallback_action_mask(obs)

    def _adapt_for_model(
        self, norm_obs: dict[str, np.ndarray], env_mask: np.ndarray
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Adapt machine-dimension tensors if the eval cluster size differs from training.

        When ``self.n_machines == self._model_n_machines`` (the normal case),
        inputs pass through untouched. When evaluating on a smaller or larger
        cluster (e.g. interactive dashboard hardware sliders), non-existent
        machine slots are padded as busy and masked out so every predicted
        action remains strictly valid for the active environment.
        """
        m_env = self.n_machines
        m_model = self._model_n_machines
        if m_env == m_model:
            return norm_obs, env_mask

        adapted_obs = dict(norm_obs)
        active_m = min(m_env, m_model)

        busy = np.ones(m_model, dtype=np.float32)
        busy[:active_m] = norm_obs["machine_busy"][:active_m]
        adapted_obs["machine_busy"] = busy

        ttc = np.ones(m_model, dtype=np.float32)
        ttc[:active_m] = norm_obs["machine_time_to_completion"][:active_m]
        adapted_obs["machine_time_to_completion"] = ttc

        model_wait = MAX_QUEUE_OBSERVE * m_model
        model_mask = np.zeros(model_wait + 1, dtype=bool)
        for job_index in range(MAX_QUEUE_OBSERVE):
            env_start = job_index * m_env
            model_start = job_index * m_model
            model_mask[model_start : model_start + active_m] = env_mask[
                env_start : env_start + active_m
            ]
        model_mask[model_wait] = bool(env_mask[self.wait_action])
        return adapted_obs, model_mask

    def _map_model_action(self, model_action: int) -> int:
        """Translate a model-space action index back to the environment's action space."""
        m_env = self.n_machines
        m_model = self._model_n_machines
        if m_env == m_model:
            return model_action

        model_wait = MAX_QUEUE_OBSERVE * m_model
        if model_action == model_wait:
            return self.wait_action
        job_index = model_action // m_model
        machine_index = model_action % m_model
        if machine_index >= m_env:
            return self.wait_action
        return self._encode(job_index, machine_index)

    def select_action(self, obs: dict, info: dict | None = None) -> int:
        """Return one valid action for ``obs``, using ``info['action_mask']`` if provided."""
        action = self._choose(obs, info=info)
        self.decision_step += 1
        return int(action)

    def _choose(self, obs: dict, info: dict | None = None) -> int:
        norm_obs = self._normalize_obs(obs)
        env_mask = self._extract_action_mask(obs, info)
        model_obs, model_mask = self._adapt_for_model(norm_obs, env_mask)

        raw_action, _ = self.model.predict(
            model_obs,
            action_masks=model_mask,
            deterministic=self.deterministic,
        )
        action = self._map_model_action(int(np.asarray(raw_action).item()))

        if action == self.wait_action:
            return self._wait("selected by MaskablePPO")

        job_index = action // self.n_machines
        machine_index = action % self.n_machines
        if (
            0 <= job_index < len(obs["job_type"])
            and int(obs["job_type"][job_index]) != JOB_TYPE_EMPTY
            and 0 <= machine_index < self.n_machines
        ):
            return self._assign(obs, job_index, machine_index)

        self._log(f"-> action={action}")
        return action
