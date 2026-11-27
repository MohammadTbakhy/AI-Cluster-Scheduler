"""Train a MaskablePPO scheduling agent on ClusterEnv and evaluate on test seeds.

Usage (from the repository root):
    python train_rl.py
    python train_rl.py --scenario realistic --timesteps 500000 --seed 42
    python train_rl.py --scenario default --timesteps 50000 --save-path models/ppo_default.zip
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import gymnasium as gym
import numpy as np

from agents import EASYBackfillPolicy, RLAgentPolicy, SmartGreedyPolicy
from agents.rl_agent import DEFAULT_MODEL_PATH, PairwiseSchedulerExtractor
from sim_env.scenarios import SCENARIOS, make_env, split_seeds
from utils.evaluation import evaluate_policy
from utils.wrappers import NormalizeObs

DEFAULT_TIMESTEPS = 500_000
DEFAULT_NET_ARCH = "128,128"
DEFAULT_GAMMA = 0.995
DEFAULT_LR = 3e-4
DEFAULT_MIN_LR = 5e-5
DEFAULT_ENT_COEF = 0.002
DEFAULT_N_STEPS = 4096
DEFAULT_BATCH_SIZE = 256
DEFAULT_EVAL_FREQ = 25_000
DEFAULT_N_TRAIN_SEEDS = 10_000
DEFAULT_N_TEST_SEEDS = 20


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


def parse_net_arch(spec: str) -> dict[str, list[int]]:
    """Parse a comma-separated MLP architecture string into SB3 ``net_arch`` dict."""
    parts = [part.strip() for part in spec.split(",") if part.strip()]
    if not parts:
        raise ValueError("--net-arch must contain at least one positive integer layer width.")
    layers = [int(part) for part in parts]
    if any(width <= 0 for width in layers):
        raise ValueError("All layer widths in --net-arch must be positive integers.")
    return {"pi": list(layers), "vf": list(layers)}


def linear_lr_schedule(
    initial_lr: float,
    min_lr: float = DEFAULT_MIN_LR,
) -> Callable[[float], float]:
    """Return an SB3 schedule decaying linearly from ``initial_lr`` to ``min_lr``.

    SB3 passes ``progress_remaining`` from 1.0 (start) down to 0.0 (end).
    """
    if initial_lr <= 0 or min_lr < 0:
        raise ValueError("initial_lr must be > 0 and min_lr must be >= 0.")
    if min_lr > initial_lr:
        raise ValueError("min_lr must be <= initial_lr.")

    def _schedule(progress_remaining: float) -> float:
        return min_lr + float(progress_remaining) * (initial_lr - min_lr)

    return _schedule


def split_train_val_seeds(
    train_seeds: list[int],
    n_val_seeds: int = 20,
) -> tuple[list[int], list[int]]:
    """Carve a fixed validation subset out of ``train_seeds`` without touching ``test_seeds``.

    When ``train_seeds`` has enough entries, the trailing ``n_val_seeds`` are held
    out exclusively for periodic best-model checkpointing; otherwise all seeds
    are reused for validation.
    """
    if not train_seeds:
        raise ValueError("train_seeds must not be empty.")
    val_count = min(n_val_seeds, len(train_seeds) // 5)
    if val_count < 1:
        return list(train_seeds), list(train_seeds)
    return list(train_seeds[:-val_count]), list(train_seeds[-val_count:])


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


def build_vec_training_env(
    scenario: str,
    train_seeds: list[int],
    seed: int = 42,
    gamma: float = DEFAULT_GAMMA,
    clip_reward: float = 10.0,
):
    """Wrap the training env with DummyVecEnv and reward-only VecNormalize.

    ``norm_obs=False`` keeps observations identical to ``NormalizeObs`` so
    inference via ``RLAgentPolicy`` needs no extra stats file, while
    ``norm_reward=True`` stabilizes ``value_loss`` and advantage estimation.
    """
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    vec_env = DummyVecEnv(
        [lambda: build_training_env(scenario=scenario, train_seeds=train_seeds, seed=seed)]
    )
    return VecNormalize(
        vec_env,
        norm_obs=False,
        norm_reward=True,
        clip_reward=clip_reward,
        gamma=gamma,
    )


def make_best_model_callback(
    eval_env: gym.Env,
    val_seeds: list[int],
    save_path: Path,
    eval_freq: int = DEFAULT_EVAL_FREQ,
    verbose: int = 1,
):
    """Build a callback that evaluates with action masks every ``eval_freq`` steps
    on raw unnormalized rewards and saves the highest-reward checkpoint directly
    to ``save_path``.
    """
    from stable_baselines3.common.callbacks import BaseCallback

    class BestModelEvalCallback(BaseCallback):
        def __init__(self) -> None:
            super().__init__(verbose=verbose)
            self.eval_env = eval_env
            self.val_seeds = list(val_seeds)
            self.save_path = Path(save_path)
            self.eval_freq = max(1, int(eval_freq))
            self.best_mean_reward = -float("inf")
            self.best_step = 0
            self.saved_best = False
            self._next_eval_step = self.eval_freq

        def _evaluate_and_checkpoint(self) -> None:
            policy = RLAgentPolicy(self.eval_env, model=self.model)
            result = evaluate_policy(self.eval_env, policy, self.val_seeds)
            summary = result["summary"]
            mean_reward = float(summary["total_reward"]["mean"])
            mean_wait = float(summary["avg_wait"]["mean"])
            mean_misalloc = float(summary["misallocations"]["mean"])
            mean_makespan = float(summary["makespan"]["mean"])

            improved = mean_reward > self.best_mean_reward
            if improved:
                self.best_mean_reward = mean_reward
                self.best_step = int(self.num_timesteps)
                self.save_path.parent.mkdir(parents=True, exist_ok=True)
                self.model.save(self.save_path)
                self.saved_best = True

            if self.verbose > 0:
                tag = " [NEW BEST -> saved]" if improved else ""
                print(
                    f"[Eval @ {self.num_timesteps:>7} steps] "
                    f"val_reward={mean_reward:>7.1f}  makespan={mean_makespan:>5.1f}  "
                    f"avg_wait={mean_wait:>5.2f}  misalloc={mean_misalloc:>4.1f}{tag}"
                )

        def _on_step(self) -> bool:
            if self.num_timesteps >= self._next_eval_step:
                self._evaluate_and_checkpoint()
                while self._next_eval_step <= self.num_timesteps:
                    self._next_eval_step += self.eval_freq
            return True

    return BestModelEvalCallback()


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
        default=DEFAULT_TIMESTEPS,
        help=f"total environment steps for MaskablePPO training (default: {DEFAULT_TIMESTEPS})",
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
        help=f"destination path for the best saved model (default: {DEFAULT_MODEL_PATH})",
    )
    parser.add_argument(
        "--net-arch",
        type=str,
        default=DEFAULT_NET_ARCH,
        help=f"comma-separated MLP hidden layer sizes for pi and vf (default: {DEFAULT_NET_ARCH})",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=DEFAULT_GAMMA,
        help=f"discount factor for future rewards/penalties (default: {DEFAULT_GAMMA})",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=DEFAULT_LR,
        help=f"initial learning rate, decaying linearly to {DEFAULT_MIN_LR:g} (default: {DEFAULT_LR:g})",
    )
    parser.add_argument(
        "--ent-coef",
        type=float,
        default=DEFAULT_ENT_COEF,
        help=f"entropy bonus coefficient for exploration (default: {DEFAULT_ENT_COEF})",
    )
    parser.add_argument(
        "--n-steps",
        type=int,
        default=DEFAULT_N_STEPS,
        help=f"rollout buffer size per PPO update (default: {DEFAULT_N_STEPS})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"minibatch size for PPO SGD updates (default: {DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--eval-freq",
        type=int,
        default=DEFAULT_EVAL_FREQ,
        help=f"steps between validation evaluations for best-model checkpointing (default: {DEFAULT_EVAL_FREQ})",
    )
    parser.add_argument(
        "--n-train-seeds",
        type=int,
        default=DEFAULT_N_TRAIN_SEEDS,
        help=f"number of training seeds from split_seeds() (default: {DEFAULT_N_TRAIN_SEEDS})",
    )
    parser.add_argument(
        "--n-test-seeds",
        type=int,
        default=DEFAULT_N_TEST_SEEDS,
        help=f"number of held-out test seeds for final evaluation (default: {DEFAULT_N_TEST_SEEDS})",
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
    fit_seeds, val_seeds = split_train_val_seeds(train_seeds)
    net_arch = parse_net_arch(args.net_arch)
    lr_schedule = linear_lr_schedule(args.lr, min_lr=DEFAULT_MIN_LR)
    save_path = Path(args.save_path)
    zip_path = _saved_zip_path(save_path)

    val_env = make_env(args.scenario)
    policy_kwargs = {
        "features_extractor_class": PairwiseSchedulerExtractor,
        "features_extractor_kwargs": {
            "machine_types": [int(t) for t in val_env.machine_types],
        },
        "net_arch": net_arch,
    }

    print(f"Scenario:    {args.scenario} - {SCENARIOS[args.scenario][0]}")
    print(f"Timesteps:   {args.timesteps}")
    print(f"Seed:        {args.seed}")
    print(f"Extractor:   PairwiseSchedulerExtractor -> net_arch={net_arch}")
    print(
        f"Hyperparams: gamma={args.gamma}, lr={args.lr:g}->{DEFAULT_MIN_LR:g}, "
        f"ent_coef={args.ent_coef}, n_steps={args.n_steps}, batch_size={args.batch_size}"
    )
    print(f"VecNormalize: norm_obs=False, norm_reward=True, clip_reward=10.0")
    print(f"Train seeds: {len(fit_seeds)} ({fit_seeds[0]}..{fit_seeds[-1]})")
    print(f"Val seeds:   {len(val_seeds)} ({val_seeds[0]}..{val_seeds[-1]})  (eval every {args.eval_freq} steps)")
    print(f"Test seeds:  {len(test_seeds)} ({test_seeds[0]}..{test_seeds[-1]})")
    print(f"Save path:   {zip_path}\n")

    train_env = build_vec_training_env(
        scenario=args.scenario,
        train_seeds=fit_seeds,
        seed=args.seed,
        gamma=args.gamma,
        clip_reward=10.0,
    )
    eval_callback = make_best_model_callback(
        eval_env=val_env,
        val_seeds=val_seeds,
        save_path=save_path,
        eval_freq=args.eval_freq,
        verbose=1,
    )

    model = MaskablePPO(
        "MultiInputPolicy",
        train_env,
        learning_rate=lr_schedule,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        gamma=args.gamma,
        ent_coef=args.ent_coef,
        policy_kwargs=policy_kwargs,
        verbose=1,
        seed=args.seed,
    )
    model.learn(total_timesteps=args.timesteps, callback=eval_callback)

    # Save final weights if no periodic checkpoint fired (e.g., timesteps < eval_freq).
    if not eval_callback.saved_best:
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(save_path)
        print(f"\nSaved final MaskablePPO model to {zip_path}")
    else:
        print(
            f"\nBest checkpoint saved to {zip_path} "
            f"(step={eval_callback.best_step}, val_reward={eval_callback.best_mean_reward:.1f})"
        )

    # Evaluate the best saved checkpoint on unseen test seeds against strong baselines.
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
