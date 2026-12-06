"""
Rebuild the whole project from the raw data, in order:

    1. src/prepare_data.py
       -> data/processed/

    2. notebooks/01_data_quality.ipynb
       -> data quality audit

    3. notebooks/02_eda.ipynb
       -> figures/fig1-fig5

    4. notebooks/03_model_training.ipynb
       -> models/, outputs/, figures/model_training/

    5. notebooks/04_model_comparison.ipynb
       -> outputs/, figures/model_comparison/

    6. notebooks/05_data_analysis.ipynb
       -> outputs/data_analysis/, figures/data_analysis/

Each notebook is executed in place, so its saved outputs
match the files generated on disk.

Run from the repository root in the project environment:

    python run_all.py
    python run_all.py --from 4
    python run_all.py --from 5
    python run_all.py --from 6

The --from argument specifies the numbered pipeline step
from which execution should begin.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    ["src/prepare_data.py"],
    ["notebooks/01_data_quality.ipynb"],
    ["notebooks/02_eda.ipynb"],
    ["notebooks/03_model_training.ipynb"],
    ["notebooks/04_model_comparison.ipynb"],
    ["notebooks/05_data_analysis.ipynb"],
]


def run(path):
    if path.endswith(".py"):
        cmd = [sys.executable, path]
    else:
        # "python -m nbconvert" (not "jupyter nbconvert") so the subcommand cannot be picked up
        # from another installation on PATH.
        cmd = [sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute",
               "--inplace", "--ExecutePreprocessor.timeout=1800", path]
    # Make the "python3" kernel resolve to this environment's Python, not a user-level
    # kernelspec that may point to another installation without the project packages.
    env = {**os.environ, "JUPYTER_PREFER_ENV_PATH": "1"}
    start = time.time()
    print(f"\n=== {path}", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True, env=env)
    print(f"    done in {time.time() - start:.0f}s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--from",
        dest="start",
        type=int,
        default=1,
        choices=range(1, len(STEPS) + 1),
        metavar="{1,2,3,4,5,6}",
        help="pipeline step to start from (1-6)"
    )
    args = parser.parse_args()
    for step, (path,) in enumerate(STEPS, start=1):
        if step >= args.start:
            run(path)
    print("\nAll steps finished.")


if __name__ == "__main__":
    main()
