"""Train only the next unfinished run (one dataset, one model, one seed), then stop. Call it again for the next.

    uv run python run_next.py

Same order as run_all.py: seed 0 on every dataset first. A run is finished once its metrics.json exists.
"""
import subprocess
import sys
from pathlib import Path

from medmnist_core.models import MODELS

projects = sorted(Path(__file__).resolve().parent.glob("projects/*/train.py"))
runs = [(train, m, seed) for seed in (0, 1, 2) for train in projects for m in MODELS]
assert len(runs) == 270, f"expected 18 datasets x 5 models x 3 seeds, found {len(runs)} runs"
todo = [(t, m, s) for t, m, s in runs if not (t.parent / "results" / f"{m}_seed{s}" / "metrics.json").exists()]
if not todo:
    print(f"all {len(runs)} runs done")
    sys.exit()
train, model, seed = todo[0]
print(f"run {len(runs) - len(todo) + 1}/{len(runs)}: {train.parent.name} {model} seed {seed}", flush=True)
sys.exit(subprocess.run([sys.executable, str(train), "--models", model, "--seeds", str(seed)]).returncode)
