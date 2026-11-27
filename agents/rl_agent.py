"""Deep Reinforcement Learning scheduling policy backed by MaskablePPO.

Wraps a trained ``sb3_contrib.MaskablePPO`` model behind the shared
``BasePolicy`` interface so it plugs directly into ``evaluate_policy()``,
``run_baselines.py``, and the Streamlit dashboard alongside the heuristic
baselines.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from agents.base_policy import BasePolicy
from sim_env.cluster_env import MAX_QUEUE_OBSERVE
from sim_env.constants import JOB_TYPE_EMPTY
from utils.wrappers import NormalizeObs

DEFAULT_MODEL_PATH = Path("models/maskable_ppo_scheduler.zip")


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
