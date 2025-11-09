# src/data_preprocess.py
import pandas as pd
import numpy as np
from pathlib import Path
import argparse

REQUIRED = ["budget_millionusd", "votes_count", "duration_min", "imdb_score"]

def normalize_cols(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = (df.columns.str.strip()
                  .str.lower()
                  .str.replace(r"[^a-z0-9_]+", "_", regex=True))
    aliases = {
        "duration": "duration_min", "runtime": "duration_min", "runtime_min": "duration_min",
        "votes": "votes_count", "vote_count": "votes_count", "num_votes": "votes_count",
        "budget": "budget_millionusd", "budget_usd": "budget_millionusd",
        "imdbscore": "imdb_score", "rating": "imdb_score"
    }
    df = df.rename(columns={k: v for k, v in aliases.items() if k in df.columns})
    return df

def cap_outliers_iqr(df: pd.DataFrame, cols) -> pd.DataFrame:
    for col in cols:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        df[col] = np.where(df[col] < lower, lower,
                    np.where(df[col] > upper, upper, df[col]))
    return df

def load_and_clean(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = normalize_cols(df)
    df = df[[c for c in df.columns if c in set(REQUIRED)]].copy()
    for c in REQUIRED:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=REQUIRED).reset_index(drop=True)
    # cap only skewed numeric cols
    df = cap_outliers_iqr(df, ["budget_millionusd", "duration_min"])
    return df

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/raw/movie_rating_dataset.csv")
    ap.add_argument("--out", default="artifacts/clean.parquet")
    args = ap.parse_args()

    Path("artifacts").mkdir(parents=True, exist_ok=True)
    df = load_and_clean(args.csv)
    df.to_parquet(args.out, index=False)
    print(f" Saved cleaned data → {args.out} | rows={len(df)} | cols={list(df.columns)}")
