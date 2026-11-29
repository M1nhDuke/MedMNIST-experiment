"""Run every project, seed by seed, so seed 0 is complete everywhere before seed 1 starts.

Finished runs are skipped, so re-running this resumes after an interruption.
"""
import subprocess
import sys
from pathlib import Path

projects = sorted(Path(__file__).resolve().parent.glob("projects/*/train.py"))
failed = []
for seed in (0, 1, 2):
    for train in projects:
        if subprocess.run([sys.executable, str(train), "--seeds", str(seed)]).returncode:
            failed.append(f"{train.parent.name} seed {seed}")
print("failed:", failed or "none")
sys.exit(bool(failed))
