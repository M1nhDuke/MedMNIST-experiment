"""Run every project: all models, seed 0.

Finished runs are skipped, so re-running this resumes after an interruption.
"""
import subprocess
import sys
from pathlib import Path

projects = sorted(Path(__file__).resolve().parent.glob("projects/*/train.py"))
failed = [t.parent.name for t in projects if subprocess.run([sys.executable, str(t)]).returncode]
print("failed:", failed or "none")
sys.exit(bool(failed))
