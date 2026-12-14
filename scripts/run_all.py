"""Run the complete pipeline in the order used for the third project report.

Usage
-----
python scripts/run_all.py                # everything (clustering → MLP → Member B → tests)
python scripts/run_all.py --skip-modelling
python scripts/run_all.py --only tests

Member B's matrix evaluates 54 configurations with repeated cross-validation and is
the slowest step; ``--skip-modelling`` reuses the tables already committed under
``outputs/modelling`` instead of recomputing them.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def steps() -> list[tuple[str, list[str]]]:
    py = sys.executable
    return [
        ("clustering", [py, "-m", "src.clustering.run_clustering",
                        "--data-dir", "data/splits",
                        "--output-dir", "outputs/clustering",
                        "--mode", "rfm"]),
        ("mlp ablation", [py, "-m", "src.prediction.mlp",
                          "--data-dir", "outputs/clustering",
                          "--output-dir", "outputs/mlp"]),
        ("member B audit", [py, "src/modelling/01_audit.py"]),
        ("member B recluster", [py, "src/modelling/02_recluster.py"]),
        ("member B matrix", [py, "src/modelling/03_experiment_matrix.py"]),
        ("tests", [py, "-m", "pytest", "-q"]),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", help="comma-separated subset, e.g. clustering,mlp")
    parser.add_argument("--skip-modelling", action="store_true")
    args = parser.parse_args()

    selected = steps()
    if args.skip_modelling:
        selected = [s for s in selected if not s[0].startswith("member B")]
    if args.only:
        wanted = {name.strip() for name in args.only.split(",")}
        selected = [s for s in selected
                    if s[0] in wanted or s[0].split()[0] in wanted or s[0] == "tests" and "tests" in wanted]

    failures = []
    for name, command in selected:
        print(f"\n=== {name} ===", flush=True)
        start = time.time()
        result = subprocess.run(command, cwd=ROOT)
        elapsed = time.time() - start
        print(f"--- {name}: exit {result.returncode} in {elapsed:.1f}s", flush=True)
        if result.returncode != 0:
            failures.append(name)

    if failures:
        print("\nFAILED:", ", ".join(failures))
        return 1
    print("\nAll selected steps completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
