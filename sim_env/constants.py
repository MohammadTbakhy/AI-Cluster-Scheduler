"""Shared encodings for the simulator (kept separate so job sources can use them
without importing ``cluster_env``, which would be a circular import).

``cluster_env`` re-exports these names, so ``from sim_env.cluster_env import
JOB_TYPE_GPU_HEAVY`` keeps working.
"""

# job_type encoding: 0 = empty slot, 1 = CPU-heavy, 2 = GPU-heavy
JOB_TYPE_EMPTY = 0
JOB_TYPE_CPU_HEAVY = 1
JOB_TYPE_GPU_HEAVY = 2
N_JOB_TYPES = 3

MACHINE_CPU = 0
MACHINE_GPU = 1
