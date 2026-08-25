#!/usr/bin/env python3
"""Interpolate two Hugging Face checkpoint directories.

The output keeps tokenizer/config files from the base checkpoint and writes a
single safetensors weight file containing:

    (1 - alpha) * base + alpha * target
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file


WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth")


def _copy_non_weights(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if item.name.startswith("."):
            continue
        if item.name == "model.safetensors.index.json":
            continue
        if item.is_file() and item.suffix in WEIGHT_SUFFIXES:
            continue
        target = dst / item.name
        if item.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)


def _weight_files(model_dir: Path) -> list[Path]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict):
            raise ValueError(f"Bad safetensors index: {index_path}")
        names = sorted({str(name) for name in weight_map.values()})
        return [model_dir / name for name in names]

    single = model_dir / "model.safetensors"
    if single.exists():
        return [single]

    files = sorted(model_dir.glob("*.safetensors"))
    if files:
        return files
    raise FileNotFoundError(f"No safetensors weights found in {model_dir}")


def _load_state(model_dir: Path) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = {}
    for path in _weight_files(model_dir):
        shard = load_file(path, device="cpu")
        overlap = set(state).intersection(shard)
        if overlap:
            sample = ", ".join(sorted(overlap)[:5])
            raise ValueError(f"Duplicate tensors while loading {path}: {sample}")
        state.update(shard)
    return state


def _interpolate_tensor(
    key: str,
    base: torch.Tensor,
    target: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    if base.shape != target.shape:
        raise ValueError(f"Shape mismatch for {key}: {base.shape} != {target.shape}")
    if base.dtype != target.dtype:
        target = target.to(base.dtype)

    if not base.is_floating_point():
        if not torch.equal(base, target):
            raise ValueError(f"Non-floating tensor differs: {key}")
        return base

    mixed = base.float().lerp(target.float(), alpha)
    return mixed.to(base.dtype)


def _metadata(base: Path, target: Path, alpha: float) -> dict[str, Any]:
    return {
        "base": str(base),
        "target": str(target),
        "alpha": alpha,
        "formula": "(1 - alpha) * base + alpha * target",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not 0.0 <= args.alpha <= 1.0:
        raise SystemExit("--alpha must be between 0 and 1")
    if args.output.exists():
        if not args.overwrite:
            raise SystemExit(f"Output exists: {args.output}")
        shutil.rmtree(args.output)

    print(f"loading base:   {args.base}")
    base_state = _load_state(args.base)
    print(f"loading target: {args.target}")
    target_state = _load_state(args.target)

    if set(base_state) != set(target_state):
        missing = sorted(set(base_state) - set(target_state))[:10]
        extra = sorted(set(target_state) - set(base_state))[:10]
        raise ValueError(f"Tensor key mismatch. missing={missing} extra={extra}")

    _copy_non_weights(args.base, args.output)
    out_state = {
        key: _interpolate_tensor(key, base_state[key], target_state[key], args.alpha)
        for key in sorted(base_state)
    }
    save_file(
        out_state,
        args.output / "model.safetensors",
        metadata={"format": "pt"},
    )
    metadata = _metadata(args.base, args.target, args.alpha)
    (args.output / "interpolation.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wrote interpolated checkpoint to {args.output}")


if __name__ == "__main__":
    main()
