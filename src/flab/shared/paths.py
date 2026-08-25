"""Filesystem path conventions used across the project.

On the RCP pod:
    /scratch                team RW workspace (~500 GB, primary)
    /shared-ro/models       course-preloaded base models (read-only)
    /shared-ro/datasets     course-preloaded HF datasets (read-only)
    /shared-rw              writable by ALL students (avoid for our data)

Locally (laptop / CI), `FLAB_SCRATCH` env var overrides /scratch.
"""

from __future__ import annotations

import os
from pathlib import Path


SCRATCH: Path = Path(os.environ.get("FLAB_SCRATCH", "/scratch"))
SHARED_RO_MODELS: Path = Path("/shared-ro/models")
SHARED_RO_DATASETS: Path = Path("/shared-ro/datasets")
SHARED_RW: Path = Path("/shared-rw")

HF_CACHE: Path = Path(os.environ.get("HF_HOME", str(SCRATCH / "hf_cache")))
WANDB_DIR: Path = Path(os.environ.get("WANDB_DIR", str(SCRATCH / "wandb")))

CKPT_ROOT: Path = SCRATCH / "checkpoints"
LEAN_PROJECT: Path = SCRATCH / "lean_project"
LEAN_CACHE: Path = SCRATCH / "lean_cache"

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
VALIDATION_SAMPLES_DIR: Path = REPO_ROOT / "validation_samples"


def ckpt_dir(domain: str, recipe: str, run_id: str) -> Path:
    """Canonical checkpoint output directory."""
    return CKPT_ROOT / domain / recipe / run_id


def assert_safe_output_dir(path: str | Path, *, purpose: str = "output") -> Path:
    """Reject checkpoint outputs under shared storage unless explicitly allowed.

    `/scratch` is the team persistent PVC. A past run used `/shared/...`, which
    was not mounted as the team checkpoint PVC in later jobs, so the checkpoint
    was only visible in the original container. Keep this guard close to the
    writer so accidental CLI overrides fail before training starts.
    """
    out = Path(path)
    if os.environ.get("FLAB_ALLOW_SHARED_OUTPUT") == "1":
        return out

    if out.is_absolute() and len(out.parts) > 1 and out.parts[1] in {"shared", "shared-rw"}:
        raise ValueError(
            f"Refusing to write {purpose} to {out}. Use /scratch/checkpoints/... "
            "for persistent team checkpoints. Set FLAB_ALLOW_SHARED_OUTPUT=1 "
            "only if you intentionally want shared storage."
        )
    return out


def ensure_runtime_dirs() -> None:
    """Create the writable runtime dirs if missing. Idempotent."""
    for d in (HF_CACHE, WANDB_DIR, CKPT_ROOT, LEAN_CACHE):
        d.mkdir(parents=True, exist_ok=True)
