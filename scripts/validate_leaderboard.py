#!/usr/bin/env python3
"""Enforce the playground's leaderboard gate on `spaces/leaderboard/leaderboard.csv`.

Rules:
  1. Every row that reports `cross_session_ba` or `loso_ba` MUST report multi-subject
     `identity_frac` and `erasure_delta` (measured via FMScope).
  2. Every pretrained Foundation Model (`category == 'eeg-fm'` or `n_params >= 100_000`)
     that reports an accuracy MUST also report WeightWatcher `alpha_mean` and `pct_alpha_lt2`
     (small scratch nets <100k params and 0-param Riemannian geometry have matrices smaller
     than WeightWatcher's `min_evals=50` RMT threshold and mark alpha as N/A).
"""

from __future__ import annotations

import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "spaces" / "leaderboard" / "leaderboard.csv"


def validate_leaderboard_df(df: pd.DataFrame) -> list[str]:
    errors: list[str] = []
    required_cols = {
        "model",
        "category",
        "task",
        "n_params",
        "cross_session_ba",
        "loso_ba",
        "alpha_mean",
        "pct_alpha_lt2",
        "identity_frac",
        "erasure_delta",
        "notes",
    }
    missing = required_cols - set(df.columns)
    if missing:
        return [f"Missing required columns: {sorted(missing)}"]

    for _, row in df.iterrows():
        model = str(row["model"])
        has_score = pd.notna(row["cross_session_ba"]) or pd.notna(row["loso_ba"])
        if not has_score:
            continue

        for id_col in ("identity_frac", "erasure_delta"):
            if pd.isna(row[id_col]):
                errors.append(f"{model}: accuracy reported without FMScope '{id_col}'")

        is_fm = str(row["category"]).strip().lower() in ("eeg-fm", "ts-fm") or (
            pd.notna(row["n_params"]) and float(row["n_params"]) >= 100_000
        )
        if is_fm:
            for ww_col in ("alpha_mean", "pct_alpha_lt2"):
                if pd.isna(row[ww_col]):
                    errors.append(f"{model}: foundation model scored without WeightWatcher '{ww_col}'")
    return errors


def main() -> int:
    df = pd.read_csv(CSV_PATH)
    errs = validate_leaderboard_df(df)
    if errs:
        print("REJECTED by audit-gate:")
        for e in errs:
            print(f"  - {e}")
        return 1
    scored = df[df["cross_session_ba"].notna() | df["loso_ba"].notna()]
    print(f"OK — {len(scored)}/{len(df)} scored rows carry complete FMScope + WeightWatcher audits.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
