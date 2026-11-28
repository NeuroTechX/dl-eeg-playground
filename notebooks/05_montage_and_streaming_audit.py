# ---
# jupyter:
#   jupytext:
#     formats: py:percent,ipynb
# ---

# %% [markdown]
# # 05 · Montage transfer & causal streaming audit (2026 Challenge Post-Mortem)
#
# Even when an EEG Foundation Model passes WeightWatcher (Notebook 04) and `FMScope` identity checks
# (Notebook 03), the **[2026 EEG/EMG Foundation Challenge (`neural-interfaces26`)](https://neural-interfaces26.github.io/)**
# exposed two real-world deployment traps that break offline academic pipelines:
#
# 1. **Trap A — Montage-Interpolation Collapse (Track 01 `THINGS-EEG2` 63-ch → `Alljoined-1.6M` 32-ch Emotiv):**
#    Fixed-grid models rely on spline channel interpolation when deployed on sparser consumer headsets.
#    How fast does a linear probe trained on a 22-channel cap degrade when evaluated on an 8-channel or
#    4-channel consumer subset *without* recalibration?
# 2. **Trap B — Non-Causal Batch Normalization vs. Causal `B = 1` Streaming (Track 02 `PROTEUS` & Track 03 `Muse`):**
#    In live BCI, windows arrive **one at a time (`B = 1`)** with `reset_state()` at each new session.
#    Centering test features using full-session `StandardScaler().fit_transform(X_test)` silently peeks
#    into the future; honest online adaptation must use `CausalSessionRecenterer`.

# %%
# %pip install braindecode moabb scikit-learn safetensors mne

# %%
import pathlib
import sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

sys.path.insert(0, str(pathlib.Path.cwd()))
from _eegfm import BNCI_22_CHANNELS, CausalSessionRecenterer, load_labram_extractor, split_by_session

from moabb.datasets import BNCI2014_001
from moabb.paradigms import LeftRightImagery

X, y_raw, meta = LeftRightImagery().get_data(dataset=BNCI2014_001(), subjects=[1])
X = X.astype(np.float32)
y = LabelEncoder().fit_transform(y_raw)
X_tr, X_te, y_tr, y_te = split_by_session(X, y, meta)

# %% [markdown]
# ## Audit 1 — Zero-shot montage drop (`22 ch` train → `22 / 8 / 4 ch` consumer test)
# We train ONE probe on `22-ch` `InterpolatedLaBraM` features (`0train`), then evaluate it on `1test`
# when only `22`, `8` (`C3, Cz, C4, CP3, CPz, CP4, Pz, POz`), or `4` (`Fz, C3, C4, Pz`) channels
# survive—measuring both representation cosine similarity and Balanced Accuracy drop.

# %%
embed_22 = load_labram_extractor(BNCI_22_CHANNELS, device="cpu", force_interpolated=True)
emb_tr_22 = embed_22(X_tr, sfreq_in=250.0)
emb_te_22 = embed_22(X_te, sfreq_in=250.0)
probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(emb_tr_22, y_tr)

subsets = {
    "Full 22-ch cap (matched)": BNCI_22_CHANNELS,
    "8-ch central strip": ["C3", "Cz", "C4", "CP3", "CPz", "CP4", "Pz", "POz"],
    "4-ch headband-like": ["Fz", "C3", "C4", "Pz"],
}

print(f"{'Test Montage':28s} {'CosSim vs 22-ch':>16s} {'Zero-Shot BalAcc':>18s}")
print("-" * 66)
for label, ch_sub in subsets.items():
    idx = [BNCI_22_CHANNELS.index(c) for c in ch_sub]
    ext = embed_22 if len(ch_sub) == 22 else load_labram_extractor(ch_sub, device="cpu", force_interpolated=True)
    emb_sub = emb_te_22 if len(ch_sub) == 22 else ext(X_te[:, idx, :], sfreq_in=250.0)
    cos = np.sum(emb_te_22 * emb_sub, axis=1) / (
        np.linalg.norm(emb_te_22, axis=1) * np.linalg.norm(emb_sub, axis=1) + 1e-8
    )
    ba = balanced_accuracy_score(y_te, probe.predict(emb_sub))
    print(f"{label:28s} {float(np.mean(cos)):16.3f} {ba:18.3f}")

# %% [markdown]
# ## Audit 2 — Causal `B = 1` session adaptation vs. transductive peeking
# Inject a realistic Day-2 baseline offset on `emb_te_22` and compare:
# 1. **Frozen train scaler** (no adaptation -> hurt by session drift),
# 2. **Causal `B = 1` `CausalSessionRecenterer`** (`reset_state()` at session start, legal in Track 02),
# 3. **Transductive `StandardScaler().fit_transform(emb_te)`** (illegal offline peeking at future trials).

# %%
rng = np.random.default_rng(0)
drift_offset = rng.normal(0.0, 1.5, size=(1, emb_te_22.shape[1])).astype(np.float32)
emb_te_drifted = emb_te_22 + drift_offset

# 1. Unadapted
ba_unadapted = balanced_accuracy_score(y_te, probe.predict(emb_te_drifted))

# 2. Legal causal B=1 recentering (feeds 1 trial at a time chronologically!)
recenterer = CausalSessionRecenterer(momentum=0.05)
recenterer.reset_state()
cal_mean = emb_tr_22.mean(axis=0, keepdims=True)
emb_te_causal = np.vstack(
    [recenterer.step(emb_te_drifted[i : i + 1]) + cal_mean for i in range(len(emb_te_drifted))]
)
ba_causal = balanced_accuracy_score(y_te, probe.predict(emb_te_causal))

# 3. Transductive full-session peeking (uses future trials t+1..T to center trial t)
emb_te_transductive = (emb_te_drifted - emb_te_drifted.mean(axis=0, keepdims=True)) + cal_mean
ba_transductive = balanced_accuracy_score(y_te, probe.predict(emb_te_transductive))

print(f"Drifted Day-2 session (no adaptation)          : {ba_unadapted:.3f}")
print(f"Causal B=1 streaming recentering (legal online): {ba_causal:.3f}")
print(f"Transductive full-session centering (peeking!) : {ba_transductive:.3f}")
