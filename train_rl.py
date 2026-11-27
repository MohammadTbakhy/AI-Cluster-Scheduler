"""Train a MaskablePPO scheduling agent on ClusterEnv and evaluate on test seeds.

Usage (from the repository root):
    python train_rl.py
    python train_rl.py --scenario realistic --timesteps 100000 --seed 42
    python train_rl.py --scenario default --timesteps 50000 --save-path models/ppo_default.zip
"""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np

from agents import EASYBackfillPolicy, RLAgentPolicy, SmartGreedyPolicy
from agents.rl_agent import DEFAULT_MODEL_PATH
from sim_env.scenarios import SCENARIOS, make_env, split_seeds
from utils.evaluation import evaluate_policy
from utils.wrappers import NormalizeObs


class SeedPoolWrapper(gym.Wrapper):
    """Sample each training episode's seed from a fixed list of training seeds.

    Stable-Baselines3 passes a seed only on the initial ``reset()`` call and
    calls ``reset(seed=None)`` on subsequent episodes. Wrapping the training
    environment with ``SeedPoolWrapper`` ensures every training episode stays
    strictly inside ``train_seeds`` so ``test_seeds`` remain completely unseen.
    """

    def __init__(self, env: gym.Env, seeds: list[int], rng_seed: int = 42) -> None:
        super().__init__(env)
        if not seeds:
            raise ValueError("SeedPoolWrapper requires at least one training seed.")
        self._seeds = list(seeds)
        self._rng = np.random.default_rng(rng_seed)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        chosen_seed = int(self._rng.choice(self._seeds))
        return self.env.reset(seed=chosen_seed, options=options)


def mask_fn(env: gym.Env) -> np.ndarray:
    """Return the current boolean action mask from the underlying ClusterEnv."""
    return env.unwrapped.action_masks()


def build_training_env(
    scenario: str,
    train_seeds: list[int],
    seed: int = 42,
) -> gym.Env:
    """Build ClusterEnv wrapped with SeedPoolWrapper, NormalizeObs, Monitor, and ActionMasker."""
    try:
        from sb3_contrib.common.wrappers import ActionMasker
        from stable_baselines3.common.monitor import Monitor
    except ImportError as exc:
        raise ImportError(
            "sb3-contrib and stable-baselines3 are required for training. "
            "Install them with: pip install -r requirements.txt"
        ) from exc

    env: gym.Env = make_env(scenario)
    env = SeedPoolWrapper(env, seeds=train_seeds, rng_seed=seed)
    env = NormalizeObs(env)
    env = Monitor(env)
    env = ActionMasker(env, mask_fn)
    return env


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--scenario",
        default="realistic",
        choices=sorted(SCENARIOS),
        help="named scenario preset from sim_env/scenarios.py (default: realistic)",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=100_000,
        help="total environment steps for MaskablePPO training (default: 100000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="random seed for training reproducibility (default: 42)",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
        help=f"destination path for the saved model (default: {DEFAULT_MODEL_PATH})",
    )
    parser.add_argument(
        "--n-train-seeds",
        type=int,
        default=100,
        help="number of training seeds from split_seeds() (default: 100)",
    )
    parser.add_argument(
        "--n-test-seeds",
        type=int,
        default=20,
        help="number of held-out test seeds for final evaluation (default: 20)",
    )
    return parser.parse_args(argv)


def _saved_zip_path(save_path: Path) -> Path:
    """Stable-Baselines3 appends '.zip' when the target path omits it."""
    return save_path if save_path.suffix == ".zip" else save_path.with_suffix(".zip")


def print_comparison(evaluations: list[dict]) -> None:
    """Print a summary comparison table matching run_baselines.py's format."""
    header = (
        f"{'policy':<12} {'reward':>9} {'makespan':>9} {'avg_wait':>9} "
        f"{'slowdown':>9} {'cpu_util':>8} {'gpu_util':>8} "
        f"{'misalloc':>9} {'invalid':>8} {'done':>5}"
    )
    print("\nHeld-out test evaluation:")
    print(header)
    print("-" * len(header))
    for ev in evaluations:
        s = ev["summary"]
        total_invalid = sum(ep["invalid_actions"] for ep in ev["episodes"])
        print(
            f"{ev['policy']:<12} "
            f"{s['total_reward']['mean']:>9.1f} "
            f"{s['makespan']['mean']:>9.1f} "
            f"{s['avg_wait']['mean']:>9.2f} "
            f"{s['avg_slowdown']['mean']:>9.2f} "
            f"{s['cpu_utilization']['mean']:>8.0%} "
            f"{s['gpu_utilization']['mean']:>8.0%} "
            f"{s['misallocations']['mean']:>9.1f} "
            f"{total_invalid:>8} "
            f"{str(ev['all_terminated']):>5}"
        )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    try:
        from sb3_contrib import MaskablePPO
    except ImportError as exc:
        raise ImportError(
            "sb3-contrib and stable-baselines3 are required for training. "
            "Install them with: pip install -r requirements.txt"
        ) from exc

    train_seeds, test_seeds = split_seeds(
        n_train=args.n_train_seeds,
        n_test=args.n_test_seeds,
    )
    save_path = Path(args.save_path)
    zip_path = _saved_zip_path(save_path)

    print(f"Scenario:    {args.scenario} - {SCENARIOS[args.scenario][0]}")
    print(f"Timesteps:   {args.timesteps}")
    print(f"Seed:        {args.seed}")
    print(f"Train seeds: {len(train_seeds)} ({train_seeds[0]}..{train_seeds[-1]})")
    print(f"Test seeds:  {len(test_seeds)} ({test_seeds[0]}..{test_seeds[-1]})")
    print(f"Save path:   {zip_path}\n")

    train_env = build_training_env(
        scenario=args.scenario,
        train_seeds=train_seeds,
        seed=args.seed,
    )
    model = MaskablePPO(
        "MultiInputPolicy",
        train_env,
        verbose=1,
        seed=args.seed,
    )
    model.learn(total_timesteps=args.timesteps)

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(save_path)
    print(f"\nSaved trained MaskablePPO model to {zip_path}")

    # Evaluate on unseen test seeds against strong heuristic baselines.
    eval_env = make_env(args.scenario)
    policies = [
        RLAgentPolicy(eval_env, model_path=zip_path),
        EASYBackfillPolicy(eval_env),
        SmartGreedyPolicy(eval_env),
    ]
    evaluations = [evaluate_policy(eval_env, policy, test_seeds) for policy in policies]
    print_comparison(evaluations)


if __name__ == "__main__":
    main()
