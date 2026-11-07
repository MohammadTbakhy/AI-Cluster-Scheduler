"""Benchmark the baseline policies on ClusterEnv using the same seeds.

Usage (from the repository root):
    python run_baselines.py                      # seeds 0..9, summary table
    python run_baselines.py --seeds 0 1 2 --per-seed
    python run_baselines.py --seeds 0 --verbose  # trace every decision
    python run_baselines.py --arrival-rate 0.7 --max-arrivals 20   # online arrivals
    python run_baselines.py --gpu-heavy-on-cpu-factor 3            # misallocation is slow
"""

from __future__ import annotations

import argparse

from agents import EASYBackfillPolicy, FIFOPolicy, GreedyPolicy, SJFPolicy
from sim_env.cluster_env import (
    JOB_TYPE_GPU_HEAVY,
    MACHINE_CPU,
    ClusterEnv,
)
from utils.evaluation import run_episode

POLICIES = [FIFOPolicy, SJFPolicy, GreedyPolicy, EASYBackfillPolicy]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--n-cpus", type=int, default=4)
    parser.add_argument("--n-gpus", type=int, default=2)
    parser.add_argument("--n-jobs", type=int, default=10, help="jobs per episode")
    parser.add_argument("--arrival-rate", type=float, default=0.0,
                        help="mean new jobs per step (Poisson); 0 = fixed queue")
    parser.add_argument("--max-arrivals", type=int, default=None,
                        help="cap on new jobs per episode (needed if arrival-rate > 0)")
    parser.add_argument("--gpu-heavy-on-cpu-factor", type=float, default=1.0,
                        help="runtime multiplier for a GPU-heavy job on a CPU")
    parser.add_argument("--wasted-gpu-penalty", type=float, default=0.0,
                        help="reward (<= 0) for a CPU-heavy job placed on a GPU")
    parser.add_argument("--per-seed", action="store_true", help="print every episode")
    parser.add_argument("--verbose", action="store_true", help="trace every decision")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    env = ClusterEnv(
        n_cpus=args.n_cpus,
        n_gpus=args.n_gpus,
        n_initial_jobs=args.n_jobs,
        arrival_rate=args.arrival_rate,
        max_arrivals=args.max_arrivals,
        runtime_factors={(JOB_TYPE_GPU_HEAVY, MACHINE_CPU): args.gpu_heavy_on_cpu_factor},
        wasted_gpu_penalty=args.wasted_gpu_penalty,
    )
    print(
        f"Cluster: {args.n_cpus} CPUs + {args.n_gpus} GPUs, "
        f"{args.n_jobs} jobs per episode, seeds={args.seeds}\n"
    )

    header = (
        f"{'policy':<8} {'seed':>6} {'reward':>9} {'makespan':>9} "
        f"{'avg_wait':>9} {'slowdown':>9} {'misalloc':>9} {'invalid':>8} {'done':>5}"
    )
    print(header)
    print("-" * len(header))

    for policy_cls in POLICIES:
        policy = policy_cls(env, verbose=args.verbose)
        results = [run_episode(env, policy, seed) for seed in args.seeds]

        if args.per_seed or args.verbose:
            for r in results:
                print(
                    f"{policy.name:<8} {r['seed']:>6} {r['total_reward']:>9.1f} "
                    f"{r['makespan']:>9} {r['avg_wait']:>9.2f} {r['avg_slowdown']:>9.2f} "
                    f"{r['misallocations']:>9} {r['invalid_actions']:>8} "
                    f"{str(r['terminated']):>5}"
                )

        n = len(results)
        print(
            f"{policy.name:<8} {'mean':>6} "
            f"{sum(r['total_reward'] for r in results) / n:>9.1f} "
            f"{sum(r['makespan'] for r in results) / n:>9.1f} "
            f"{sum(r['avg_wait'] for r in results) / n:>9.2f} "
            f"{sum(r['avg_slowdown'] for r in results) / n:>9.2f} "
            f"{sum(r['misallocations'] for r in results) / n:>9.1f} "
            f"{sum(r['invalid_actions'] for r in results):>8} "
            f"{str(all(r['terminated'] for r in results)):>5}"
        )


if __name__ == "__main__":
    main()
