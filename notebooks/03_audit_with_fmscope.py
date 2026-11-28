# ---
# jupyter:
#   jupytext:
#     formats: py:percent,ipynb
# ---

# %% [markdown]
# # 03 · Audit for the identity trap (`FMScope`)
#
# A frozen EEG foundation model can look accurate on pooled cohorts by encoding **subject identity**
# (1/f spectral slope, skull thickness, electrode impedance) whenever identity correlates with the
# label. **[FMScope](https://github.com/Jimmy110101013/fmscope)** (*The Identity Trap in EEG Foundation
# Models*, `arXiv:2606.06647`) turns *"is this score real?"* into numbers against a combinatorial null:
#
# 1. **Part 1 (2 seconds, zero downloads):** Inject synthetic subject→label leakage and watch
#    `erasure_label_ba_delta` (`LEACE`, Belrose et al. 2023) catch the mirage red-handed.
# 2. **Part 2 (Real 4-subject `BNCI2014_001` audit):** Compare frozen `InterpolatedLaBraM` against
#    unaligned vs. **Riemannian-recentered** Tangent Space representations—watching Riemannian
#    whitening collapse `subject_frac` toward the chance null!

# %%
# %pip install "fmscope @ git+https://github.com/Jimmy110101013/fmscope@09885016a00db6c7de0074304c455c50685100c9" pyriemann moabb

# %% [markdown]
# ## Part 1 — Catching injected identity leakage on synthetic data

# %%
import numpy as np
from fmscope.data import synthetic_cohort
from fmscope.verdict import AuditConfig, audit_cell


class FlattenFM:
    def __call__(self, x):
        arr = np.asarray(x)
        return arr[:, :, ::20].reshape(arr.shape[0], -1)


def summarise(row: dict) -> dict:
    return {
        "subject_frac": round(float(row["subject_frac"]), 3),
        "null_subject": round(float(row["null_subject_frac_mean"]), 3),
        "excess_subj_x": round(float(row["excess_subject_ratio"]), 1),
        "erase_helps_label(Δ)": round(float(row["erasure_label_ba_delta"]), 3),
        "erase_interpretable": int(row["erasure_interpretable"]),
    }


for leak in (False, True):
    coh = synthetic_cohort(
        n_subjects=6, n_channels=8, n_samples=200, leak_subject_into_label=leak, seed=0
    )
    row = audit_cell(coh, FlattenFM(), config=AuditConfig(f"synthetic_leak={leak}", device="cpu"))
    print(f"leak={str(leak):5s} -> {summarise(row)}")

# %% [markdown]
# * Clean cohort (`leak=False`): erasing the linear subject axis (`LEACE`) leaves or improves label
#   decoding (`Δ ≥ 0`).
# * Leaky cohort (`leak=True`): erasing subject identity **collapses** label accuracy (`Δ << 0`)—proving
#   the probe was reading *who* the person was, not the mental state.

# %% [markdown]
# ## Part 2 — Audit `LaBraM` vs. Unaligned & Aligned `pyRiemann` across Subjects 1–5
# Note: `FMScope`'s LEACE probe uses 5-fold `StratifiedGroupKFold` over subjects, so always pass >= 5 subjects!

# %%
import pathlib
import sys
from moabb.datasets import BNCI2014_001
from moabb.paradigms import LeftRightImagery
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from pyriemann.utils.mean import mean_riemann
try:
    from pyriemann.geometry.base import invsqrtm
except ImportError:
    from pyriemann.utils.base import invsqrtm
from fmscope.data import InMemoryCohort

sys.path.insert(0, str(pathlib.Path.cwd()))
from _eegfm import BNCI_22_CHANNELS, LABRAM_SFREQ, load_labram_extractor, resample_to

subjects = [1, 2, 3, 4, 5]
X, y_raw, meta = LeftRightImagery().get_data(dataset=BNCI2014_001(), subjects=subjects)
X = X.astype("float32")
subj = meta["subject"].to_numpy()
labels = (y_raw == y_raw[0]).astype(int)

Xr = resample_to(X, sfreq_in=250.0, sfreq_out=LABRAM_SFREQ).astype("float32")
# Note: FMScope `InMemoryCohort` expects each recording's `windows` to be 3D `(n_windows, C, T)`.
cohort = InMemoryCohort(
    [(int(s), int(lbl), w[np.newaxis, ...]) for s, lbl, w in zip(subj, labels, Xr)],
    n_channels=len(BNCI_22_CHANNELS),
    sfreq=LABRAM_SFREQ,
)

# 1. Frozen LaBraM
_embed = load_labram_extractor(BNCI_22_CHANNELS, device="cpu")
emb_labram = _embed(Xr, sfreq_in=LABRAM_SFREQ)

# 2. Unaligned vs. Subject-Recentered Riemannian Tangent Space
covs = Covariances("oas").fit_transform(X.astype(np.float64))
ts_unaligned = TangentSpace(metric="riemann").fit_transform(covs).astype(np.float32)

covs_aligned = np.empty_like(covs)
for s in subjects:
    m = subj == s
    W = invsqrtm(mean_riemann(covs[m]))
    covs_aligned[m] = np.einsum("ij,njk,kl->nil", W, covs[m], W)
ts_aligned = TangentSpace(metric="riemann").fit_transform(covs_aligned).astype(np.float32)


class CachedExtractor:
    def __init__(self, feats: np.ndarray) -> None:
        self.feats = feats
        self.pos = 0

    def __call__(self, batch):
        n = len(batch)
        out = self.feats[self.pos : self.pos + n]
        self.pos += n
        return out


for name, mat in [
    ("Frozen LaBraM", emb_labram),
    ("Riemannian TS (Unaligned)", ts_unaligned),
    ("Riemannian TS (Aligned)", ts_aligned),
]:
    row = audit_cell(cohort, CachedExtractor(mat), config=AuditConfig(name, device="cpu"))
    print(f"{name:26s} -> {summarise(row)}")

# %% [markdown]
# ## Why the Audited Leaderboard Enforces This
# Look at `subject_frac` before and after Riemannian alignment vs. frozen `LaBraM`: raw EEG
# representations heavily carry who the subject is (`subject_frac` many multiples above null), whereas
# geometric recentering strips out per-subject covariance baselines! Every scored row in
# `spaces/leaderboard/leaderboard.csv` must report these `FMScope` columns (`audit-gate.yml`).
#
# **Next:** `04_weightwatcher_alpha.py`
