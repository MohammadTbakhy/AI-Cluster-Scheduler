"""Benchmark the baseline policies on ClusterEnv using the same seeds.

Usage (from the repository root):
    python run_baselines.py                      # seeds 0..9, summary table
    python run_baselines.py --seeds 0 1 2 --per-seed
    python run_baselines.py --seeds 0 --verbose  # trace every decision
    python run_baselines.py --scenario realistic                   # a named preset
    python run_baselines.py --list-scenarios
    python run_baselines.py --with-random --ci --out results.csv   # lower bound, CIs, export
    python run_baselines.py --rl-model models/maskable_ppo_scheduler.zip  # include trained RL agent
    python run_baselines.py --arrival-rate 0.7 --max-arrivals 20   # online arrivals
    python run_baselines.py --gpu-heavy-on-cpu-factor 3            # misallocation is slow
"""

from __future__ import annotations

import argparse
from pathlib import Path

from agents import (
    EASYBackfillPolicy,
    FIFOPolicy,
    GreedyPolicy,
    RandomValidPolicy,
    RLAgentPolicy,
    SJFPolicy,
    SmartGreedyPolicy,
)
from agents.rl_agent import DEFAULT_MODEL_PATH
from sim_env.cluster_env import ClusterEnv
from sim_env.constants import JOB_TYPE_GPU_HEAVY, MACHINE_CPU
from sim_env.scenarios import SCENARIOS, scenario_kwargs
from utils.evaluation import evaluate_policy, export_results

POLICIES = [FIFOPolicy, SJFPolicy, GreedyPolicy, SmartGreedyPolicy, EASYBackfillPolicy]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--scenario", default="default", choices=sorted(SCENARIOS),
                        help="named preset (see --list-scenarios); the flags below override it")
    parser.add_argument("--list-scenarios", action="store_true",
                        help="print the available scenarios and exit")
    # The flags below are None unless given, so they only override the scenario.
    parser.add_argument("--n-cpus", type=int, default=None, help="default 4")
    parser.add_argument("--n-gpus", type=int, default=None, help="default 2")
    parser.add_argument("--n-jobs", type=int, default=None, help="jobs at time 0 (default 10)")
    parser.add_argument("--arrival-rate", type=float, default=None,
                        help="mean new jobs per step (Poisson); 0 = fixed queue")
    parser.add_argument("--max-arrivals", type=int, default=None,
                        help="cap on new jobs per episode (needed if arrival-rate > 0)")
    parser.add_argument("--gpu-heavy-on-cpu-factor", type=float, default=None,
                        help="runtime multiplier for a GPU-heavy job on a CPU")
    parser.add_argument("--wasted-gpu-penalty", type=float, default=None,
                        help="reward (<= 0) for a CPU-heavy job placed on a GPU")
    parser.add_argument("--with-random", action="store_true",
                        help="also run the random-valid lower-bound policy")
    parser.add_argument("--rl-model", type=str, default=None, metavar="FILE",
                        help=f"path to a trained MaskablePPO model (auto-included if {DEFAULT_MODEL_PATH} exists)")
    parser.add_argument("--ci", action="store_true",
                        help="print mean +/- 95%% confidence half-width under each policy")
    parser.add_argument("--out", metavar="FILE",
                        help="save per-episode results to FILE (.csv) or with summaries (.json)")
    parser.add_argument("--per-seed", action="store_true", help="print every episode")
    parser.add_argument("--verbose", action="store_true", help="trace every decision")
    return parser.parse_args()


def build_env(args: argparse.Namespace) -> ClusterEnv:
    """Scenario preset first, then any explicitly given command-line override."""
    kwargs = scenario_kwargs(args.scenario)
    overrides = {
        "n_cpus": args.n_cpus,
        "n_gpus": args.n_gpus,
        "n_initial_jobs": args.n_jobs,
        "arrival_rate": args.arrival_rate,
        "max_arrivals": args.max_arrivals,
        "wasted_gpu_penalty": args.wasted_gpu_penalty,
    }
    kwargs.update({key: value for key, value in overrides.items() if value is not None})
    if args.gpu_heavy_on_cpu_factor is not None:
        factors = dict(kwargs.get("runtime_factors", {}))
        factors[(JOB_TYPE_GPU_HEAVY, MACHINE_CPU)] = args.gpu_heavy_on_cpu_factor
        kwargs["runtime_factors"] = factors
    return ClusterEnv(**kwargs)


def resolve_rl_model_path(
    rl_model_arg: str | None,
    default_path: Path = DEFAULT_MODEL_PATH,
) -> Path | None:
    """Return the RL model path to benchmark, or None if unavailable.

    If ``rl_model_arg`` is explicitly provided, it must exist on disk.
    Otherwise, the default model path is included automatically when present.
    """
    if rl_model_arg is not None:
        path = Path(rl_model_arg)
        if not path.is_file():
            raise FileNotFoundError(f"RL model file not found: {path}")
        return path
    return default_path if default_path.is_file() else None


def main() -> None:
    args = parse_args()
    if args.list_scenarios:
        for name, (description, _) in SCENARIOS.items():
            print(f"{name:<20} {description}")
        return
    env = build_env(args)
    print(f"Scenario: {args.scenario} - {SCENARIOS[args.scenario][0]}")
    print(
        f"Cluster: {env.n_cpus} CPUs + {env.n_gpus} GPUs, "
        f"{env.n_initial_jobs} jobs at time 0, seeds={args.seeds}\n"
    )

    header = (
        f"{'policy':<11} {'seed':>6} {'reward':>9} {'makespan':>9} "
        f"{'avg_wait':>9} {'slowdown':>9} {'cpu_util':>8} {'gpu_util':>8} "
        f"{'misalloc':>9} {'invalid':>8} {'done':>5}"
    )
    print(header)
    print("-" * len(header))

    policy_classes = POLICIES + ([RandomValidPolicy] if args.with_random else [])
    policy_instances = [policy_cls(env, verbose=args.verbose) for policy_cls in policy_classes]
    rl_model_path = resolve_rl_model_path(args.rl_model)
    if rl_model_path is not None:
        policy_instances.append(
            RLAgentPolicy(env, model_path=rl_model_path, verbose=args.verbose)
        )

    evaluations = []
    for policy in policy_instances:
        evaluation = evaluate_policy(env, policy, args.seeds)
        evaluations.append(evaluation)
        results = evaluation["episodes"]

        if args.per_seed or args.verbose:
            for r in results:
                print(
                    f"{policy.name:<11} {r['seed']:>6} {r['total_reward']:>9.1f} "
                    f"{r['makespan']:>9} {r['avg_wait']:>9.2f} {r['avg_slowdown']:>9.2f} "
                    f"{r['cpu_utilization']:>8.0%} {r['gpu_utilization']:>8.0%} "
                    f"{r['misallocations']:>9} {r['invalid_actions']:>8} "
                    f"{str(r['terminated']):>5}"
                )

        n = len(results)
        print(
            f"{policy.name:<11} {'mean':>6} "
            f"{sum(r['total_reward'] for r in results) / n:>9.1f} "
            f"{sum(r['makespan'] for r in results) / n:>9.1f} "
            f"{sum(r['avg_wait'] for r in results) / n:>9.2f} "
            f"{sum(r['avg_slowdown'] for r in results) / n:>9.2f} "
            f"{sum(r['cpu_utilization'] for r in results) / n:>8.0%} "
            f"{sum(r['gpu_utilization'] for r in results) / n:>8.0%} "
            f"{sum(r['misallocations'] for r in results) / n:>9.1f} "
            f"{sum(r['invalid_actions'] for r in results):>8} "
            f"{str(all(r['terminated'] for r in results)):>5}"
        )
        if args.ci:
            summary = evaluation["summary"]
            print(
                f"{'':<11} {'+/-95%':>6} {summary['total_reward']['ci95']:>9.1f} "
                f"{summary['makespan']['ci95']:>9.1f} {summary['avg_wait']['ci95']:>9.2f} "
                f"{summary['avg_slowdown']['ci95']:>9.2f} "
                f"{summary['cpu_utilization']['ci95']:>8.0%} "
                f"{summary['gpu_utilization']['ci95']:>8.0%} "
                f"{summary['misallocations']['ci95']:>9.1f}"
            )

    if args.out:
        meta = {"scenario": args.scenario, "seeds": args.seeds, "n_cpus": env.n_cpus,
                "n_gpus": env.n_gpus}
        export_results(evaluations, args.out, meta)
        print(f"\nResults saved to {args.out}")


if __name__ == "__main__":
    main()
