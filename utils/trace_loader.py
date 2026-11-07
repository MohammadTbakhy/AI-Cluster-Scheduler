"""Read a job trace (CSV) into the format expected by ``TraceJobSource``.

Expected columns (header required, extra columns are ignored):
- ``arrival_time``: when the job is submitted (any numeric time unit).
- ``runtime``: how long the job runs (same unit).
- ``job_type``: ``cpu`` / ``gpu`` (also ``1`` / ``2``) = CPU-heavy / GPU-heavy.

Times are divided by ``time_unit`` and rounded up to whole simulation steps, so
a trace in seconds with ``time_unit=60`` becomes steps of one minute. A runtime
is never less than 1 step. By default the earliest arrival is shifted to time 0.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

from sim_env.constants import JOB_TYPE_CPU_HEAVY, JOB_TYPE_GPU_HEAVY

_TYPE_NAMES = {
    "cpu": JOB_TYPE_CPU_HEAVY,
    "1": JOB_TYPE_CPU_HEAVY,
    "gpu": JOB_TYPE_GPU_HEAVY,
    "2": JOB_TYPE_GPU_HEAVY,
}
_REQUIRED = ("arrival_time", "runtime", "job_type")


def load_trace_csv(
    path: str | Path, time_unit: float = 1.0, shift_to_zero: bool = True
) -> list[dict]:
    """Return a list of ``{"arrival_time", "exec_time", "job_type"}`` dicts."""
    if time_unit <= 0:
        raise ValueError("time_unit must be > 0.")
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in _REQUIRED if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"Trace file is missing columns: {missing}")
        rows = list(reader)
    if not rows:
        raise ValueError("Trace file has no jobs.")

    jobs = []
    for line_no, row in enumerate(rows, start=2):  # line 1 is the header
        type_name = row["job_type"].strip().lower()
        if type_name not in _TYPE_NAMES:
            raise ValueError(f"Line {line_no}: unknown job_type '{row['job_type']}'.")
        arrival = float(row["arrival_time"]) / time_unit
        runtime = float(row["runtime"]) / time_unit
        if arrival < 0 or runtime <= 0:
            raise ValueError(f"Line {line_no}: need arrival_time >= 0 and runtime > 0.")
        jobs.append(
            {
                "arrival_time": math.ceil(arrival - 1e-9),
                "exec_time": float(max(1, math.ceil(runtime - 1e-9))),
                "job_type": _TYPE_NAMES[type_name],
            }
        )

    if shift_to_zero:
        first = min(job["arrival_time"] for job in jobs)
        for job in jobs:
            job["arrival_time"] -= first
    return jobs
