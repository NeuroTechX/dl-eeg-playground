"""Unit and audit-gate tests for NeuroTechX dl-eeg-playground v2026.0."""

from __future__ import annotations

import pathlib
import py_compile

import numpy as np
import pandas as pd
import pytest

from _eegfm import (
    BNCI_22_CHANNELS,
     LABRAM_N_TIMES,
    MODELS,
    WEIGHTWATCHER_SUMMARY,
    CausalSessionRecenterer,
    fit_window,
    resample_to,
    split_by_session,
)
from validate_leaderboard import CSV_PATH, validate_leaderboard_df

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_model_registry_and_weightwatcher_metadata() -> None:
    assert len(MODELS) >= 7
    assert MODELS["REVE"][1] is True  # gated RUA
    assert WEIGHTWATCHER_SUMMARY["LaBraM"]["pct_alpha_lt2"] < 10.0
    assert WEIGHTWATCHER_SUMMARY["BENDR"]["pct_alpha_lt2"] > 60.0
    assert len(BNCI_22_CHANNELS) == 22


def test_resample_and_fit_window_grid() -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, 22, 1000)).astype(np.float32)  # 4s @ 250 Hz
    xr = resample_to(x, sfreq_in=250.0, sfreq_out=200.0)
    assert xr.shape == (4, 22, 800)
    xw = fit_window(xr, n_times=LABRAM_N_TIMES)
    assert xw.shape == (4, 22, 3000)
    # Center 800 samples should match xr; edges should be zero-padded
    assert np.allclose(xw[:, :, :1100], 0.0)
    assert np.allclose(xw[:, :, 1100:1900], xr, atol=1e-5)


def test_split_by_session_prevents_session_mixing() -> None:
    X = np.arange(40).reshape(20, 2, 1).astype(np.float32)
    y = np.array([0, 1] * 10)
    meta = pd.DataFrame({"session": ["0train"] * 12 + ["1test"] * 8})
    X_tr, X_te, y_tr, y_te = split_by_session(X, y, meta)
    assert len(X_tr) == 12 and len(X_te) == 8
    assert float(X_tr.max()) < float(X_te.min())


def test_causal_session_recenterer_strictly_causal() -> None:
    rng = np.random.default_rng(42)
    clean = rng.normal(0.0, 1.0, size=(32, 8))
    shifted = clean + 25.0

    rec = CausalSessionRecenterer(momentum=0.05)
    rec.reset_state()
    out_stream = np.vstack([rec.step(shifted[i : i + 1]) for i in range(len(shifted))])

    # Changing future samples must NEVER alter earlier causal outputs!
    shifted_future_mod = shifted.copy()
    shifted_future_mod[16:] += 500.0
    rec.reset_state()
    out_mod = np.vstack([rec.step(shifted_future_mod[i : i + 1]) for i in range(len(shifted))])
    assert np.allclose(out_stream[:16], out_mod[:16])
    assert abs(float(out_stream[-1].mean())) < 1.5


def test_fmscope_synthetic_identity_leak_detection() -> None:
    pytest.importorskip("fmscope")
    from fmscope.data import synthetic_cohort
    from fmscope.verdict import AuditConfig, audit_cell

    class SimpleExtractor:
        def __call__(self, x):
            arr = np.asarray(x)
            return arr[:, :, ::20].reshape(arr.shape[0], -1)

    coh_clean = synthetic_cohort(n_subjects=6, n_channels=8, n_samples=200, leak_subject_into_label=False, seed=0)
    coh_leaky = synthetic_cohort(n_subjects=6, n_channels=8, n_samples=200, leak_subject_into_label=True, seed=0)
    r_clean = audit_cell(coh_clean, SimpleExtractor(), config=AuditConfig("clean", device="cpu"))
    r_leaky = audit_cell(coh_leaky, SimpleExtractor(), config=AuditConfig("leaky", device="cpu"))
    # Erasing linear subject axis must hurt the leaky cohort dramatically more than the clean cohort
    assert float(r_leaky["erasure_label_ba_delta"]) < float(r_clean["erasure_label_ba_delta"]) - 0.15


def test_leaderboard_audit_gate_enforced() -> None:
    df = pd.read_csv(CSV_PATH)
    assert validate_leaderboard_df(df) == []

    # Injecting an unaudited FM accuracy MUST fail the gate
    rogue = pd.DataFrame(
        [
            {
                "model": "UnauditedFM-200M",
                "category": "eeg-fm",
                "task": "BNCI2014_001-LR",
                "n_params": 200_000_000,
                "cross_session_ba": 0.89,
                "loso_ba": 0.78,
                "alpha_mean": np.nan,
                "pct_alpha_lt2": np.nan,
                "identity_frac": np.nan,
                "erasure_delta": np.nan,
                "notes": "sneaky PR",
            }
        ]
    )
    errs = validate_leaderboard_df(pd.concat([df, rogue], ignore_index=True))
    assert len(errs) >= 2


def test_all_jupytext_notebooks_compile() -> None:
    nb_files = sorted((ROOT / "notebooks").glob("[0-9]*.py"))
    assert len(nb_files) >= 6
    for nb in nb_files:
        py_compile.compile(str(nb), doraise=True)
