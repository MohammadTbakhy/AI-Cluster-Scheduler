"""Unit and integration tests for RLAgentPolicy, train_rl.py, and integrations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from gymnasium import spaces

import run_baselines
import train_rl
from agents import BasePolicy, RLAgentPolicy
from agents.rl_agent import DEFAULT_MODEL_PATH
from dashboard.simulator import RL_POLICY_LABEL, get_available_policies
from sim_env.cluster_env import MAX_QUEUE_OBSERVE, ClusterEnv
from sim_env.scenarios import make_env
from utils.evaluation import METRIC_KEYS, evaluate_policy
from utils.wrappers import NormalizeObs


class _StubMaskableModel:
    """Minimal MaskablePPO-like stub for fast, dependency-free policy unit tests."""

    def __init__(self, n_machines: int) -> None:
        self.observation_space = spaces.Dict(
            {
                "machine_busy": spaces.Box(0.0, 1.0, shape=(n_machines,), dtype=np.float32),
            }
        )
        self.last_obs: dict[str, np.ndarray] | None = None
        self.last_mask: np.ndarray | None = None
        self.last_deterministic: bool | None = None

    def predict(self, obs, action_masks=None, deterministic=True):
        self.last_obs = obs
        self.last_mask = action_masks
        self.last_deterministic = deterministic
        valid = np.flatnonzero(action_masks)
        # Prefer the first valid assignment action; fall back to WAIT when none exist.
        return np.array(valid[0], dtype=np.int64), None


# ----- Policy wrapper tests (run even without sb3-contrib installed) ----------


def test_rl_policy_normalizes_obs_and_uses_info_mask():
    env = ClusterEnv()
    normalizer = NormalizeObs(env)
    stub = _StubMaskableModel(n_machines=env.n_machines)
    policy = RLAgentPolicy(env, model=stub)

    assert isinstance(policy, BasePolicy)
    assert policy.name == "MaskablePPO"

    obs, info = env.reset(seed=0)
    action = policy.select_action(obs, info)

    assert stub.last_deterministic is True
    assert stub.last_mask is not None
    assert np.array_equal(stub.last_mask, info["action_mask"])
    assert env.action_masks()[action]

    expected_norm = normalizer.observation(obs)
    for key, expected_val in expected_norm.items():
        assert stub.last_obs[key].dtype == np.float32
        assert np.allclose(stub.last_obs[key], expected_val)


def test_rl_policy_fallback_mask_matches_env_without_info():
    env = ClusterEnv()
    stub = _StubMaskableModel(n_machines=env.n_machines)
    policy = RLAgentPolicy(env, model=stub)

    obs, _ = env.reset(seed=3)
    terminated = truncated = False
    while not (terminated or truncated):
        expected_mask = env.action_masks()
        action = policy.select_action(obs)  # no info passed (evaluate_policy signature)
        assert np.array_equal(stub.last_mask, expected_mask)
        assert expected_mask[action]
        obs, _, terminated, truncated, _ = env.step(action)


def test_rl_policy_runs_through_evaluate_policy_with_stub():
    env = ClusterEnv()
    policy = RLAgentPolicy(env, model=_StubMaskableModel(n_machines=env.n_machines))
    result = evaluate_policy(env, policy, seeds=[0, 1])

    assert result["policy"] == "MaskablePPO"
    assert result["n_episodes"] == 2
    assert set(result["summary"]) == set(METRIC_KEYS)
    assert all(ep["invalid_actions"] == 0 for ep in result["episodes"])


def test_rl_policy_adapts_cleanly_to_smaller_cluster():
    # Simulates a 6-machine model evaluated on a 3-machine dashboard cluster.
    small_env = ClusterEnv(n_cpus=2, n_gpus=1, n_initial_jobs=5)
    stub_6 = _StubMaskableModel(n_machines=6)
    policy = RLAgentPolicy(small_env, model=stub_6)

    obs, _ = small_env.reset(seed=7)
    action = policy.select_action(obs)
    assert stub_6.last_obs["machine_busy"].shape == (6,)
    assert stub_6.last_mask.shape == (MAX_QUEUE_OBSERVE * 6 + 1,)
    assert small_env.action_masks()[action]

    result = evaluate_policy(small_env, policy, seeds=[0])
    assert result["episodes"][0]["invalid_actions"] == 0


def test_rl_policy_missing_model_raises_file_not_found(tmp_path):
    env = ClusterEnv()
    missing = tmp_path / "does_not_exist.zip"
    with pytest.raises(FileNotFoundError, match="Trained MaskablePPO model not found"):
        RLAgentPolicy(env, model_path=missing)


# ----- CLI, training wrapper & dashboard integration tests --------------------


def test_run_baselines_resolve_rl_model_path(tmp_path):
    dummy_model = tmp_path / "model.zip"
    dummy_model.write_bytes(b"placeholder")

    assert run_baselines.resolve_rl_model_path(str(dummy_model)) == dummy_model
    assert run_baselines.resolve_rl_model_path(None, default_path=dummy_model) == dummy_model
    assert (
        run_baselines.resolve_rl_model_path(None, default_path=tmp_path / "missing.zip")
        is None
    )
    with pytest.raises(FileNotFoundError):
        run_baselines.resolve_rl_model_path(str(tmp_path / "missing.zip"))


def test_dashboard_available_policies_includes_rl_only_when_model_exists(tmp_path):
    missing = tmp_path / "missing.zip"
    assert RL_POLICY_LABEL not in get_available_policies(model_path=missing)

    present = tmp_path / "maskable_ppo_scheduler.zip"
    present.write_bytes(b"placeholder")
    policies = get_available_policies(model_path=present)
    assert RL_POLICY_LABEL in policies


def test_train_rl_parse_args_defaults():
    args = train_rl.parse_args([])
    assert args.scenario == "realistic"
    assert args.timesteps == 500_000
    assert args.seed == 42
    assert args.net_arch == "128,128"
    assert args.gamma == pytest.approx(0.995)
    assert args.lr == pytest.approx(3e-4)
    assert args.ent_coef == pytest.approx(0.002)
    assert args.n_steps == 4096
    assert args.batch_size == 256
    assert args.eval_freq == 25_000
    assert args.n_train_seeds == 10_000
    assert Path(args.save_path) == DEFAULT_MODEL_PATH


def test_parse_net_arch_and_linear_lr_schedule():
    assert train_rl.parse_net_arch("128,128") == {"pi": [128, 128], "vf": [128, 128]}
    assert train_rl.parse_net_arch("256, 64") == {"pi": [256, 64], "vf": [256, 64]}
    with pytest.raises(ValueError):
        train_rl.parse_net_arch("")
    with pytest.raises(ValueError):
        train_rl.parse_net_arch("128,0")

    sched = train_rl.linear_lr_schedule(3e-4, min_lr=5e-5)
    assert sched(1.0) == pytest.approx(3e-4)
    assert sched(0.5) == pytest.approx(1.75e-4)
    assert sched(0.0) == pytest.approx(5e-5)

    fit_seeds, val_seeds = train_rl.split_train_val_seeds(list(range(10_000)))
    assert len(fit_seeds) == 9980 and len(val_seeds) == 20
    assert set(fit_seeds).isdisjoint(val_seeds)


def test_seed_pool_wrapper_uses_only_train_seeds_reproducibly():
    train_seeds = [10, 20, 30]
    env1 = train_rl.SeedPoolWrapper(ClusterEnv(), seeds=train_seeds, rng_seed=42)
    env2 = train_rl.SeedPoolWrapper(ClusterEnv(), seeds=train_seeds, rng_seed=42)

    for _ in range(5):
        obs1, _ = env1.reset()
        obs2, _ = env2.reset()
        assert np.array_equal(obs1["job_type"], obs2["job_type"])
        assert np.array_equal(obs1["job_exec_time"], obs2["job_exec_time"])


# ----- End-to-end MaskablePPO integration tests (requires sb3-contrib) --------


@pytest.fixture(scope="module")
def trained_dummy_model_path(tmp_path_factory) -> Path:
    """Train a tiny 100-step MaskablePPO model with VecNormalize + PairwiseSchedulerExtractor."""
    sb3_contrib = pytest.importorskip("sb3_contrib")
    from agents.rl_agent import PairwiseSchedulerExtractor

    MaskablePPO = sb3_contrib.MaskablePPO

    tmp_dir = tmp_path_factory.mktemp("rl_model")
    model_path = tmp_dir / "dummy_maskable_ppo.zip"

    train_env = train_rl.build_vec_training_env(
        scenario="default",
        train_seeds=[0, 1, 2],
        seed=42,
        gamma=0.995,
        clip_reward=10.0,
    )
    val_env = make_env("default")
    callback = train_rl.make_best_model_callback(
        eval_env=val_env,
        val_seeds=[3],
        save_path=model_path,
        eval_freq=64,
        verbose=0,
    )
    model = MaskablePPO(
        "MultiInputPolicy",
        train_env,
        learning_rate=train_rl.linear_lr_schedule(3e-4, min_lr=5e-5),
        gamma=0.995,
        ent_coef=0.002,
        policy_kwargs={
            "features_extractor_class": PairwiseSchedulerExtractor,
            "features_extractor_kwargs": {
                "machine_types": [int(t) for t in val_env.machine_types],
            },
            "net_arch": train_rl.parse_net_arch("128,128"),
        },
        n_steps=64,
        batch_size=32,
        n_epochs=1,
        verbose=0,
        seed=42,
    )
    model.learn(total_timesteps=100, callback=callback)
    assert callback.saved_best is True
    assert model_path.is_file()
    return model_path


def test_maskable_ppo_policy_initializes_and_produces_valid_masked_actions(
    trained_dummy_model_path: Path,
):
    env = make_env("default")
    policy = RLAgentPolicy(env, model_path=trained_dummy_model_path)

    obs, info = env.reset(seed=0)
    policy.reset()
    terminated = truncated = False
    steps = 0
    while not (terminated or truncated) and steps < 25:
        action = policy.select_action(obs, info)
        assert 0 <= action <= env.wait_action
        assert env.action_masks()[action]
        obs, _, terminated, truncated, info = env.step(action)
        assert info["invalid_action"] is False
        steps += 1
    assert steps > 0


def test_maskable_ppo_policy_runs_through_evaluate_policy(
    trained_dummy_model_path: Path,
):
    env = make_env("default")
    policy = RLAgentPolicy(env, model_path=trained_dummy_model_path)
    result = evaluate_policy(env, policy, seeds=[0, 1])

    assert result["policy"] == "MaskablePPO"
    assert result["n_episodes"] == 2
    assert set(result["summary"]) == set(METRIC_KEYS)
    assert all(ep["invalid_actions"] == 0 for ep in result["episodes"])


def test_maskable_ppo_policy_works_on_smaller_cluster(
    trained_dummy_model_path: Path,
):
    small_env = ClusterEnv(n_cpus=2, n_gpus=1, n_initial_jobs=4)
    policy = RLAgentPolicy(small_env, model_path=trained_dummy_model_path)
    result = evaluate_policy(small_env, policy, seeds=[0])

    assert result["episodes"][0]["invalid_actions"] == 0


def test_pairwise_scheduler_extractor_shapes_and_edge_cases():
    th = pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from agents.rl_agent import PairwiseSchedulerExtractor

    for n_cpus, n_gpus in ((4, 2), (2, 0), (0, 2)):
        base_env = ClusterEnv(n_cpus=n_cpus, n_gpus=n_gpus)
        norm_env = NormalizeObs(base_env)
        extractor = PairwiseSchedulerExtractor(
            norm_env.observation_space,
            machine_types=[int(t) for t in base_env.machine_types],
        )
        obs, _ = norm_env.reset(seed=0)
        batch = {k: th.as_tensor(v, dtype=th.float32).unsqueeze(0) for k, v in obs.items()}
        out = extractor(batch)
        assert out.shape == (1, extractor.features_dim)
        assert th.isfinite(out).all()

        # Also verify empty queue (all zeros) produces finite outputs with no NaNs.
        empty_batch = {k: th.zeros_like(v) for k, v in batch.items()}
        empty_out = extractor(empty_batch)
        assert empty_out.shape == (1, extractor.features_dim)
        assert th.isfinite(empty_out).all()
