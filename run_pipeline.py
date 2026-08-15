"""
One-command pipeline runner: regenerates data, DB, and all output tables
in order (Stage 1 -> Stage 6), then prints the headline business-impact
summary. Run this after cloning to reproduce all results from scratch.

Usage:
    python run_pipeline.py
"""

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"

STEPS = [
    ("Stage 1a: Generating synthetic Q-commerce dataset", "generate_data.py"),
    ("Stage 1b: Building & validating SQLite database", "db.py"),
    ("Stage 2: Computing descriptive risk metrics (CSL, pL, pD, RPN)", "risk_metrics.py"),
    ("Stage 3: Fitting demand forecasts (Holt-Winters, 1,500 series)", "forecasting.py"),
    ("Stage 4: Running Monte Carlo stockout simulation", "simulation.py"),
    ("Stage 5: Optimizing safety stock policy (grid search)", "optimization.py"),
    ("Stage 6: Translating results to rupee business impact", "financial_impact.py"),
]

if __name__ == "__main__":
    t0 = time.time()
    for label, script in STEPS:
        print(f"\n{'=' * 70}\n{label}\n{'=' * 70}")
        result = subprocess.run([sys.executable, script], cwd=SRC)
        if result.returncode != 0:
            print(f"FAILED at: {script}")
            sys.exit(1)
    print(f"\n\nFull pipeline completed in {time.time() - t0:.1f}s.")
    print("Run `streamlit run dashboard/app.py` to view the interactive dashboard.")
