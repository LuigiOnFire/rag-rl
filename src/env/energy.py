import logging
import os
from typing import Dict, List, Optional, Tuple

from codecarbon import EmissionsTracker

logger = logging.getLogger(__name__)


def resolve_allocated_gpu_ids() -> Optional[List[int]]:
    """
    Resolve the exact GPU device ID(s) allocated to this job so CodeCarbon only
    tracks our GPU(s) via NVML rather than summing all GPUs on a shared HPC node.

    Checks CUDA_VISIBLE_DEVICES first, then SLURM_STEP_GPUS / SLURM_JOB_GPUS.
    Returns a list of integer device indices when parseable, or None if no
    explicit GPU IDs are set (e.g., CPU-only run).
    """
    for env_key in ("CUDA_VISIBLE_DEVICES", "SLURM_STEP_GPUS", "SLURM_JOB_GPUS"):
        raw = (os.environ.get(env_key) or "").strip()
        if not raw or raw.lower() in ("none", "void", "nodevfiles"):
            continue
        parsed: List[int] = []
        valid = True
        for part in raw.split(","):
            token = part.strip()
            if not token:
                continue
            try:
                parsed.append(int(token))
            except ValueError:
                # Handle Slurm MIG / UUID strings or non-integer tokens safely
                valid = False
                break
        if valid and parsed:
            return parsed
    return None


def create_emissions_tracker(
    measure_power_secs: float = 15.0,
    tracking_mode: str = "process",
) -> Tuple[EmissionsTracker, Optional[List[int]]]:
    """
    Initialize and start a process- and GPU-scoped CodeCarbon EmissionsTracker
    while temporarily hiding SLURM_* env vars (which can cause CodeCarbon's
    internal Slurm parser to fail inside containers).

    Note: `start_task()` / `stop_task()` capture synchronous hardware deltas at
    exact task boundaries, so keeping `measure_power_secs=15.0` avoids a
    CodeCarbon 3.2.x `PeriodicScheduler` thread-storm when `tracking_mode="process"`
    scans `/proc` on busy many-core HPC nodes.
    """
    gpu_ids = resolve_allocated_gpu_ids()

    hidden_slurm_vars = {}
    for key in list(os.environ.keys()):
        if key.startswith("SLURM"):
            hidden_slurm_vars[key] = os.environ.pop(key)

    try:
        kwargs = {
            "measure_power_secs": measure_power_secs,
            "save_to_file": False,
            "log_level": "error",
            "tracking_mode": tracking_mode,
            "allow_multiple_runs": True,
        }
        if gpu_ids is not None:
            kwargs["gpu_ids"] = gpu_ids

        tracker = EmissionsTracker(**kwargs)
        tracker.start()
        logger.info(
            "CodeCarbon initialized (tracking_mode=%s, gpu_ids=%s, interval=%.2fs)",
            tracking_mode,
            gpu_ids,
            measure_power_secs,
        )
        return tracker, gpu_ids
    finally:
        os.environ.update(hidden_slurm_vars)


def extract_task_energy(task) -> Dict[str, float]:
    """
    Extract total, GPU, CPU, and RAM energy (in Joules) from a CodeCarbon task object.
    """
    data = getattr(task, "emissions_data", task) if task is not None else None
    if data is None:
        return {"total_joules": 0.0, "gpu_joules": 0.0, "cpu_joules": 0.0, "ram_joules": 0.0}

    def _to_j(attr: str) -> float:
        val = getattr(data, attr, None)
        if val is None:
            return 0.0
        try:
            return float(val) * 3_600_000.0
        except (TypeError, ValueError):
            return 0.0

    total_j = _to_j("energy_consumed")
    gpu_j = _to_j("gpu_energy")
    cpu_j = _to_j("cpu_energy")
    ram_j = _to_j("ram_energy")
    return {
        "total_joules": total_j,
        "gpu_joules": gpu_j,
        "cpu_joules": cpu_j,
        "ram_joules": ram_j,
    }
