"""Reproducibility: seeding + wandb run setup.

Wandb is OPTIONAL — if `wandb` is not installed, or the user sets
`WANDB_MODE=disabled` in the env, every helper here becomes a no-op that
returns None. Callers don't need to guard against absence themselves.

Setup checklist (per pod):
1. Set `WANDB_API_KEY=<your-key>` in your shell before running submit_train.sh
   (it forwards the env var to the runai job).
2. Project defaults to `flab-cs552` (override in configs/base.yaml).
3. Runs land in `/scratch/wandb` (WANDB_DIR is env-wired by submit_train.sh).
4. To disable wandb for a run: set `WANDB_MODE=disabled` or pass
   `wandb.mode=disabled` on the Hydra CLI.
"""

from __future__ import annotations

import logging
import os
import random
from datetime import datetime
from typing import TYPE_CHECKING, Any

from .paths import WANDB_DIR

if TYPE_CHECKING:
    from omegaconf import DictConfig

log = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, PyTorch (CPU + CUDA), and HF transformers."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    try:
        from transformers import set_seed as hf_set_seed
        hf_set_seed(seed)
    except ImportError:
        pass


def wandb_run_name(domain: str, recipe: str, suffix: str = "") -> str:
    """E.g. math__sft__20260511_1530 or math__es__lean__20260514_0930."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    parts = [domain, recipe]
    if suffix:
        parts.append(suffix)
    parts.append(ts)
    return "__".join(parts)


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    """Cross-compatible getter for DictConfig | dict | None."""
    if cfg is None:
        return default
    if hasattr(cfg, "get"):
        return cfg.get(key, default)
    return default


def init_wandb(
    cfg: "DictConfig | dict[str, Any]",
    *,
    run_name: str | None = None,
) -> Any:
    """Initialise a wandb run from a Hydra config. Returns the run object,
    or None if wandb is unavailable / disabled / already-running.

    Reads from `cfg.wandb`:
        project  (default "flab-cs552")
        entity   (default None — uses your default team/user)
        mode     (default None — "online"/"offline"/"disabled")
        tags     (default [] — appended after auto-tags from domain/recipe)
        notes    (default None)

    Auto-adds tags: cfg.domain.name and cfg.training.recipe when present.
    """
    try:
        import wandb
    except ImportError:
        log.info("wandb not installed — skipping run init")
        return None

    if wandb.run is not None:
        return wandb.run

    wandb_cfg = _cfg_get(cfg, "wandb", {}) or {}
    project = _cfg_get(wandb_cfg, "project", "flab-cs552")
    entity = _cfg_get(wandb_cfg, "entity", None)
    mode = _cfg_get(wandb_cfg, "mode", None)
    user_tags = list(_cfg_get(wandb_cfg, "tags", []) or [])
    notes = _cfg_get(wandb_cfg, "notes", None)

    # Auto-tags from cfg.domain / cfg.training so the wandb UI can filter
    # without us hand-tagging each run.
    auto_tags: list[str] = []
    domain_cfg = _cfg_get(cfg, "domain", None)
    if domain_cfg is not None:
        name = _cfg_get(domain_cfg, "name", None)
        if name:
            auto_tags.append(f"domain:{name}")
    training_cfg = _cfg_get(cfg, "training", None)
    if training_cfg is not None:
        recipe = _cfg_get(training_cfg, "recipe", None)
        if recipe:
            auto_tags.append(f"recipe:{recipe}")
    tags = auto_tags + user_tags

    try:
        from omegaconf import OmegaConf
        config_payload = OmegaConf.to_container(cfg, resolve=True)  # type: ignore[arg-type]
    except (ImportError, ValueError, TypeError):
        config_payload = dict(cfg) if isinstance(cfg, dict) else {}

    wandb_dir = str(os.environ.get("WANDB_DIR", str(WANDB_DIR)))
    try:
        os.makedirs(wandb_dir, exist_ok=True)
    except OSError:
        pass

    init_kwargs = dict(
        project=project,
        entity=entity,
        name=run_name,
        config=config_payload,
        dir=wandb_dir,
        tags=tags or None,
        notes=notes,
    )
    if mode is not None:
        init_kwargs["mode"] = mode

    try:
        run = wandb.init(**init_kwargs)
    except Exception as exc:  # noqa: BLE001 — wandb init must never crash training
        log.warning("wandb.init failed (%s); continuing without wandb", exc)
        return None

    log.info(
        "wandb run: %s (%s)",
        getattr(run, "name", "?"),
        getattr(run, "url", "<no url>"),
    )
    return run


def log_metrics(metrics: dict[str, Any], *, step: int | None = None) -> None:
    """Log a dict of scalar metrics to the active wandb run (no-op if absent).

    Use this from the ES loop (and any other non-Trainer code path) so we
    don't have to gate every `wandb.log` call on whether wandb is installed.
    """
    try:
        import wandb
    except ImportError:
        return
    if wandb.run is None:
        return
    try:
        wandb.log(metrics, step=step)
    except Exception as exc:  # noqa: BLE001
        log.debug("wandb.log failed: %s", exc)


def finish_wandb() -> None:
    """Close the active wandb run if any. Safe to call multiple times."""
    try:
        import wandb
    except ImportError:
        return
    if wandb.run is not None:
        try:
            wandb.finish()
        except Exception as exc:  # noqa: BLE001
            log.debug("wandb.finish failed: %s", exc)
