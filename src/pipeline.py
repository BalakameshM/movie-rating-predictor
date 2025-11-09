# pipeline stub
import os, subprocess, sys
from pathlib import Path

def run_step(cmd, desc):
    print(f"\n🔹 {desc}")
    print(f"   → {cmd}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f" Step failed: {desc}")
        sys.exit(result.returncode)
    print(f" Completed: {desc}")

if __name__ == "__main__":
    Path("artifacts").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)

    # Step 1 — Preprocessing
    run_step(
        "python src/data_preprocess.py --csv data/raw/movie_rating_dataset.csv --out artifacts/clean.parquet",
        "Data Preprocessing"
    )

    # Step 2 — Training
    run_step(
        "python src/train_model.py --clean artifacts/clean.parquet --version 1.0.0",
        "Model Training"
    )

    # Step 3 — Evaluation
    run_step(
        "python src/evaluate_model.py",
        "Model Evaluation"
    )

    print("\n Pipeline executed successfully — artifacts and models updated.")
