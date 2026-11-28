# Tier 2 — Cluster Recipes & Leaderboard Contribution Gate

Tier 1 (`notebooks/00–05` + HuggingFace Spaces) runs on any laptop or browser with zero GPU setup.
Tier 2 covers full multi-dataset benchmark sweeps and submitting **audited** entries to
[`spaces/leaderboard/leaderboard.csv`](../spaces/leaderboard/leaderboard.csv).

> Full `NeuralBench` v0.4 sweeps take ~1,750 GPU-hours across 36 tasks. Use Slurm + Apptainer on a
> cluster (single-GPU GB10 / H100 templates live in [`m9h/emeg-fm/scripts`](https://github.com/m9h/emeg-fm/tree/main/scripts)
> and Benchopt submission runners live in [`neural-interfaces26/2026-competition`](https://github.com/neural-interfaces26/2026-competition)).

## 1. The Benchmark Spine (`facebookresearch/neuroai` v0.4.0)

```bash
uv pip install "neuralfetch>=0.4.0" "neuralset>=0.4.0" "neuraltrain>=0.4.0" "neuralbench>=0.4.0"
```

## 2. The Audit Gate (Required Before Any Accuracy Listing)

CI (`.github/workflows/audit-gate.yml` running `scripts/validate_leaderboard.py`) **rejects** any
PR that adds a `cross_session_ba` or `loso_ba` score without its audit columns:

1. **`FMScope` Multi-Subject Identity Audit (`notebooks/03_audit_with_fmscope.py`):**
   Populate `identity_frac` (`subject_frac`) and `erasure_delta` (`erasure_label_ba_delta` under
   LEACE linear subject-axis erasure) across $\ge 5$ subjects (`FMScope` runs 5-fold
   `StratifiedGroupKFold` across subjects). Single-subject numbers are invalid.
2. **`WeightWatcher` HT-SR Spectral Audit (`notebooks/04_weightwatcher_alpha.py`):**
   Every pretrained Foundation Model (`category == 'eeg-fm'` or `n_params >= 100,000`) must populate
   `alpha_mean` and `pct_alpha_lt2` (`min_evals=50`). Zero-parameter Riemannian models and tiny
   `<100k`-param convnets leave `alpha_mean` blank (`N/A`) while still reporting `n_params` and
   both `FMScope` identity columns.
3. **Leak-Free Evaluation Only:**
   Splits must follow `session` (`0train` → `1test`) and `subject` (`LeaveOneGroupOut`), never
   random `train_test_split` across pooled sessions or overlapping windows.
