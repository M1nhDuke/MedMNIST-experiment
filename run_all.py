"""Run every project: all models, seed 0. Extra arguments go to each train.py, e.g. `run_all.py --seeds 1`.

Finished runs are skipped, so re-running this resumes after an interruption.
"""
import subprocess
import sys
from pathlib import Path

projects = sorted(Path(__file__).resolve().parent.glob("projects/*/train.py"))
failed = [t.parent.name for t in projects if subprocess.run([sys.executable, str(t), *sys.argv[1:]]).returncode]
print("failed:", failed or "none")
sys.exit(bool(failed))
