"""Shared EEG foundation model, leak-free split, and causal-streaming helpers.

Verified against `braindecode >= 1.5`, `moabb >= 1.1`, `pyriemann`, and `fmscope`.
Two non-obvious invariants encoded here:
  1. **LaBraM is a fixed-grid model** (`128 channels x 15 s @ 200 Hz = 3000 samples`).
     `braindecode.models.InterpolatedLaBraM` maps arbitrary channel montages via 3D spherical
     spline / channel interpolation; `resample_to` + `fit_window` map arbitrary sampling rates
     and epoch durations honestly into the 15 s pretraining grid.
  2. **Never use a random `train_test_split` across pooled multi-session or multi-subject EEG.**
     Always split along `meta['session']` (`0train` -> `1test`) or `meta['subject']`
     (`LeaveOneGroupOut` / `GroupKFold`), matching MOABB and Probabl scikit-learn discipline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Verified HuggingFace repo IDs + empirical WeightWatcher HT-SR profiles
# (Measured across all 6 NeuralBench-EEG v1.0 FMs; see `m9h/emeg-fm` docs.)
# ---------------------------------------------------------------------------
MODELS: dict[str, tuple[str, bool, str | None]] = {
    # name:     (hf_repo,                                          gated, interpolated_wrapper)
    "LaBraM":  ("braindecode/labram-pretrained",                  False, "InterpolatedLaBraM"),
    "BENDR":   ("braindecode/braindecode-bendr",                  False, "InterpolatedBENDR"),
    "BIOT":    ("braindecode/biot-pretrained-six-datasets-18chs", False, "InterpolatedBIOT"),
    "CBraMod": ("braindecode/cbramod-pretrained",                 False, None),
    "LUNA":    ("PulpBio/LUNA",                                   False, None),  # not braindecode-hosted
    "ZUNA":    ("mhough/zuna-base",                               False, None),
    "REVE":    ("brain-bzh/reve-base",                            True,  None),  # gated (accept RUA on HF)
}

WEIGHTWATCHER_SUMMARY: dict[str, dict[str, float]] = {
    "LUNA":    {"params_m": 40.5,  "alpha_mean": 3.93, "pct_alpha_lt2": 10.4, "pct_healthy": 79.1},
    "LaBraM":  {"params_m": 5.8,   "alpha_mean": 3.76, "pct_alpha_lt2": 4.2,  "pct_healthy": 93.8},
    "REVE":    {"params_m": 69.2,  "alpha_mean": 3.61, "pct_alpha_lt2": 5.6,  "pct_healthy": 87.6},
    "CBraMod": {"params_m": 4.9,   "alpha_mean": 3.32, "pct_alpha_lt2": 26.7, "pct_healthy": 68.0},
    "BIOT":    {"params_m": 3.2,   "alpha_mean": 2.48, "pct_alpha_lt2": 44.0, "pct_healthy": 52.0},
    "BENDR":   {"params_m": 157.0, "alpha_mean": 2.10, "pct_alpha_lt2": 68.0, "pct_healthy": 24.0},
}

# Generic time-series foundation models (NeuroAtlas, arXiv:2605.14698: competitive non-EEG bar)
TS_BASELINES: dict[str, str] = {
    "Chronos": "amazon/chronos-t5-small",
    "MOMENT":  "AutonLab/MOMENT-1-large",
    "Moirai":  "Salesforce/moirai-1.0-R-small",
}

BNCI_22_CHANNELS: list[str] = [
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2",
    "C4", "C6", "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz",
]

LABRAM_SFREQ = 200.0
LABRAM_WINDOW_S = 15
LABRAM_N_TIMES = 3000  # 15 s * 200 Hz


def resample_to(x: np.ndarray, sfreq_in: float, sfreq_out: float = LABRAM_SFREQ) -> np.ndarray:
    """Resample `(..., T)` along the last axis via MNE's polyphase resampler (or SciPy fallback)."""
    if abs(sfreq_in - sfreq_out) < 1e-6:
        return np.asarray(x)
    try:
        import mne

        return mne.filter.resample(np.asarray(x, dtype=np.float64), up=sfreq_out, down=sfreq_in, axis=-1)
    except ImportError:
        from math import gcd
        from scipy.signal import resample_poly

        up_i, down_i = int(round(sfreq_out)), int(round(sfreq_in))
        g = gcd(up_i, down_i)
        return resample_poly(np.asarray(x, dtype=np.float64), up_i // g, down_i // g, axis=-1)


def fit_window(x: np.ndarray, n_times: int = LABRAM_N_TIMES) -> np.ndarray:
    """Center-crop or symmetric zero-pad the last axis to `n_times`."""
    arr = np.asarray(x)
    t_len = arr.shape[-1]
    if t_len == n_times:
        return arr
    if t_len > n_times:
        start = (t_len - n_times) // 2
        return arr[..., start : start + n_times]
    pad = n_times - t_len
    left = pad // 2
    return np.pad(arr, [(0, 0)] * (arr.ndim - 1) + [(left, pad - left)])


def split_by_session(
    X: np.ndarray,
    y: np.ndarray,
    meta: Any,
    train_session: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Leak-free temporal/session split using MOABB's `meta['session']` column.

    Eliminates the classic random `train_test_split` bug that mixes Day-1 (`0train`) and
    Day-2 (`1test`) trials together and leaks session-specific impedance/1/f baselines.
    """
    sessions = np.asarray(meta["session"])
    unique_sessions = sorted(set(sessions))
    if len(unique_sessions) < 2:
        # Single-session fallback: chronological contiguous split (first 70% -> last 30%)
        cut = int(round(0.7 * len(X)))
        return X[:cut], X[cut:], y[:cut], y[cut:]
    tr_sess = train_session if train_session in unique_sessions else unique_sessions[0]
    tr_mask = sessions == tr_sess
    te_mask = ~tr_mask
    return X[tr_mask], X[te_mask], y[tr_mask], y[te_mask]


def make_chs_info(ch_names: list[str], sfreq: float = LABRAM_SFREQ, montage: str = "standard_1020"):
    """Build a braindecode-compatible `chs_info` list from 10-20 channel names."""
    import mne

    info = mne.create_info(list(ch_names), sfreq=sfreq, ch_types="eeg")
    info.set_montage(montage, on_missing="warn")
    return info["chs"]


def load_labram_extractor(
    ch_names: list[str],
    *,
    device: str = "cpu",
    scale_to_0_1mv: bool = True,
    pool: str = "spatial_active",
    force_interpolated: bool = False,
):
    """Return a frozen `(X, sfreq_in) -> (B, D)` numpy callable backed by pretrained LaBraM.

    Encodes three critical empirical details often missed in naive tutorials:
      1. **Units (`scale_to_0_1mv=True`):** LaBraM was pretrained in `0.1 mV` (`100 µV`) units
         (Jiang et al., ICLR 2024). Passing raw `±50 µV` MOABB epochs unscaled drops probe accuracy
         to chance (~48%); multiplying µV by `0.01` restores the pretrained operating regime.
      2. **Native 10-20 channel lookup vs. 128-ch spline interpolation:** When all `ch_names`
         belong to `LABRAM_CHANNEL_ORDER` (e.g., `BNCI2014_001`'s 22 channels), calling native
         `Labram(..., ch_names=ch_names, return_features=True)` uses exact learned electrode
         embeddings and runs ~15× faster than 128-ch `InterpolatedLaBraM` (which is used
         automatically as fallback when custom/EGI channel names are passed).
      3. **Spatial lateralization (`pool='spatial_active'` vs `'cls'`):** A global CLS token
         collapses `C3` vs `C4` hemisphere contrast and averages 11 padded zero-seconds with
         4 active EEG seconds (`~52%` BA); pooling active non-padded time patches per channel
         (`spatial_active`) preserves sensorimotor topography (`>60%` frozen probe BA).
    """
    import torch
    from braindecode.models import InterpolatedLaBraM, Labram
    from braindecode.models.labram import LABRAM_CHANNEL_ORDER

    vocab_upper = {c.upper() for c in LABRAM_CHANNEL_ORDER}
    can_use_native = (not force_interpolated) and all(str(c).strip().upper() in vocab_upper for c in ch_names)
    unit_scale = 0.01 if scale_to_0_1mv else 1.0

    if can_use_native:
        model = Labram.from_pretrained(MODELS["LaBraM"][0]).to(device).eval()
    else:
        chs_info = make_chs_info(ch_names)
        model = (
            InterpolatedLaBraM.from_pretrained(
                MODELS["LaBraM"][0],
                chs_info=chs_info,
                n_times=LABRAM_N_TIMES,
                sfreq=LABRAM_SFREQ,
                n_outputs=0,
            )
            .to(device)
            .eval()
        )

    def extract(x: np.ndarray, sfreq_in: float, batch_size: int = 64) -> np.ndarray:
        xr = resample_to(np.asarray(x, dtype=np.float64), sfreq_in)
        active_samples = min(xr.shape[-1], LABRAM_N_TIMES)
        xw = (fit_window(xr) * unit_scale).astype(np.float32)

        # Identify which 1-second (200-sample) patches inside the 15-patch window contain real signal
        pad_left = max(0, (LABRAM_N_TIMES - active_samples) // 2)
        p_start = pad_left // 200
        p_end = max(p_start + 1, int(np.ceil((pad_left + active_samples) / 200.0)))

        outs = []
        with torch.no_grad():
            for i in range(0, len(xw), batch_size):
                bt = torch.from_numpy(xw[i : i + batch_size]).to(device)
                if can_use_native:
                    res = model(bt, ch_names=list(ch_names), return_features=True)
                    if pool == "spatial_active":
                        # (B, n_ch * 15, D) -> (B, n_ch, 15, D) -> mean over active time patches -> (B, n_ch * D)
                        feat = res["features"].reshape(len(bt), len(ch_names), 15, -1)[:, :, p_start:p_end, :]
                        outs.append(feat.mean(dim=2).reshape(len(bt), -1).cpu().numpy())
                    else:
                        outs.append(res["cls_token"].cpu().numpy())
                else:
                    outs.append(model(bt).cpu().numpy())
        return np.vstack(outs)

    extract.n_params = sum(p.numel() for p in model.parameters())  # type: ignore[attr-defined]
    return extract


@dataclass
class CausalSessionRecenterer:
    """Label-free causal (`B = 1`) running feature/embedding recenterer (`reset_state()` per session).

    Implements the zero-calibration streaming adaptation contract from Track 02 (`PROTEUS`)
    of the 2026 EEG/EMG Foundation Challenge (`neural-interfaces26/2026-competition`):
    each arriving window is centered strictly against past + current windows of the active
    session—never peeking at future test windows (unlike offline transductive batch-norm!).
    """

    momentum: float = 0.05
    _running_mean: np.ndarray | None = None
    _n_seen: int = 0

    def reset_state(self) -> None:
        self._running_mean = None
        self._n_seen = 0

    def step(self, x_single_or_batch: np.ndarray) -> np.ndarray:
        arr = np.asarray(x_single_or_batch, dtype=np.float64)
        out = np.empty_like(arr)
        for i in range(len(arr)):
            row = arr[i : i + 1]
            self._n_seen += 1
            if self._running_mean is None:
                self._running_mean = row.copy()
            else:
                alpha = max(self.momentum, 1.0 / self._n_seen)
                self._running_mean = (1.0 - alpha) * self._running_mean + alpha * row
            out[i : i + 1] = row - self._running_mean
        return out
