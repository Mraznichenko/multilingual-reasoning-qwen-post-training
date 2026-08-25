#!/usr/bin/env python3
"""Materialize multilingual eval rows from a Hydra data config to JSONL."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

from omegaconf import OmegaConf


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-config", required=True)
    parser.add_argument("--domain", default="multilingual")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    cfg = OmegaConf.load(Path("configs/data") / f"{args.data_config}.yaml")
    module = importlib.import_module(f"flab.domains.{args.domain}.data_prep")
    loader = getattr(module, cfg.loader)
    kwargs = OmegaConf.to_container(cfg.kwargs, resolve=True) or {}
    rows = loader(**kwargs)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(
                json.dumps(
                    {"prompt": row.prompt, "answer": row.answer, **row.meta},
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(f"wrote {len(rows)} rows to {args.output}")
    print(json.dumps({"rows_total": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
