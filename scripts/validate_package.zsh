#!/usr/bin/env zsh
set -euo pipefail

for script in scripts/*.zsh workflows/*.zsh; do
  zsh -n "${script}"
done

for script in docker/*.sh; do
  bash -n "${script}"
done

python -m compileall -q scripts src evaluate

python - <<'PY'
import importlib.util
import re
from pathlib import Path

required = [
    Path("README.md"),
    Path("RESULTS.md"),
    Path("workflows/01_train_selected.zsh"),
    Path("workflows/02_train_report_variants.zsh"),
    Path("workflows/03_build_interpolation.zsh"),
    Path("workflows/04_evaluate_report_models.zsh"),
    Path("workflows/05_push_checkpoint.zsh"),
]
missing = [str(path) for path in required if not path.is_file()]
if missing:
    raise SystemExit(f"Missing required multilingual package files: {missing}")

secret_pattern = re.compile(r"hf_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}")
for path in Path(".").rglob("*"):
    if not path.is_file() or any(part in {".git", "__pycache__"} for part in path.parts):
        continue
    try:
        text = path.read_text()
    except UnicodeDecodeError:
        continue
    if secret_pattern.search(text):
        raise SystemExit(f"Credential-like token found in {path}")

results = Path("RESULTS.md").read_text()
if "Global-MMLU" not in results or "| ProX | ProX-S |" in results:
    raise SystemExit("RESULTS.md does not contain the final Global-MMLU comparison.")

if importlib.util.find_spec("omegaconf") is None:
    print("OmegaConf is unavailable locally; YAML composition check skipped.")
else:
    from omegaconf import OmegaConf

    for path in sorted(Path("configs").rglob("*.yaml")):
        OmegaConf.load(path)
    print("Multilingual package syntax, provenance, credentials, and YAML validation passed.")
PY
