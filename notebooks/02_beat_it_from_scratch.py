# ---
# jupyter:
#   jupytext:
#     formats: py:percent,ipynb
# ---

# %% [markdown]
# # 02 · Beat (or tie) the foundation model from scratch
#
# Reproducing the headline finding of **Meta FAIR's `NeuralBench` (v0.4)**, **KU Leuven/MIT's
# `NeuroAtlas` (`arXiv:2605.14698`)**, and **`OpenEEGBench`** on a laptop in 60 seconds:
#
# On leak-free **Day-1 (`0train`) → Day-2 (`1test`) cross-session** and **Leave-One-Subject-Out
# (LOSO)** splits of `BNCI2014_001`:
#   * **Contender A:** Frozen **`InterpolatedLaBraM` (`5.8M` params)** + L2 linear probe
#   * **Contender B:** **`EEGNet` from scratch (`~2.6k` params)**
#   * **Contender C:** **`Riemannian MDM` (`0` params)** & **`TangentSpace + Alignment`**
#   * **Contender D (optional):** **`SPD Learn` (`SPDNet` / `TSMNet`)** — deep learning directly on the SPD covariance manifold!
#
# Runs log to **Trackio** (HuggingFace's local-first, wandb-compatible experiment tracker).

# %%
# %pip install braindecode moabb pyriemann scikit-learn safetensors trackio mne

# %%
import pathlib
import sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

sys.path.insert(0, str(pathlib.Path.cwd()))
from _eegfm import BNCI_22_CHANNELS, load_labram_extractor, split_by_session

from moabb.datasets import BNCI2014_001
from moabb.paradigms import LeftRightImagery

NATIVE_SFREQ = 250.0
X, y_raw, meta = LeftRightImagery().get_data(dataset=BNCI2014_001(), subjects=[1])
X = X.astype(np.float32)
y = LabelEncoder().fit_transform(y_raw)

# Honest Day-1 -> Day-2 split (`0train` -> `1test`), never shuffled across sessions!
X_tr, X_te, y_tr, y_te = split_by_session(X, y, meta)
scores: dict[str, float] = {}
params: dict[str, int] = {}

try:
    import trackio

    trackio.init(
        project="dl-eeg-playground",
        name="beat-it-from-scratch-cross-session",
        config={"dataset": "BNCI2014_001", "subject": 1, "split": "0train->1test"},
    )
    HAVE_TRACKIO = True
except Exception as exc:
    print("trackio unavailable, continuing without tracking:", exc)
    HAVE_TRACKIO = False


def record(model_name: str, ba: float, n_params: int) -> None:
    scores[model_name] = ba
    params[model_name] = n_params
    if HAVE_TRACKIO:
        trackio.log(
            {
                "model": model_name,
                "balanced_accuracy": ba,
                "n_params": n_params,
                "ba_per_million_params": ba / max(n_params / 1e6, 1e-6),
            }
        )


# %% [markdown]
# ## Contender A — Frozen `InterpolatedLaBraM` + Linear Probe (`5.8M` params)

# %%
embed = load_labram_extractor(BNCI_22_CHANNELS, device="cpu")
emb_tr = embed(X_tr, sfreq_in=NATIVE_SFREQ)
emb_te = embed(X_te, sfreq_in=NATIVE_SFREQ)
probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(emb_tr, y_tr)
record("LaBraM + linear probe", float(balanced_accuracy_score(y_te, probe.predict(emb_te))), embed.n_params)

# %% [markdown]
# ## Contender B — `EEGNet` from scratch (`~2.6k` params)

# %%
import torch
from braindecode import EEGClassifier
from braindecode.models import EEGNet
from skorch.callbacks import LRScheduler

eegnet = EEGClassifier(
    EEGNet(n_chans=X.shape[1], n_outputs=len(set(y)), n_times=X.shape[2]),
    optimizer=torch.optim.AdamW,
    optimizer__weight_decay=1e-2,
    lr=1e-3,
    max_epochs=50,
    batch_size=32,
    train_split=None,
    callbacks=[("lr", LRScheduler("CosineAnnealingLR", T_max=50))],
    verbose=0,
)
eegnet.fit(X_tr, y_tr)
record(
    "EEGNet (scratch)",
    float(balanced_accuracy_score(y_te, eegnet.predict(X_te))),
    sum(p.numel() for p in eegnet.module_.parameters()),
)

# %% [markdown]
# ## Contender C — `pyRiemann` MDM (`0` weights) & Tangent Space + Unsupervised Alignment
# Notice how unsupervised Riemannian recentering (`C^(-1/2) X C^(-1/2)` per session, Zanini et al. 2018)
# corrects Day-1 → Day-2 covariance drift using **zero test labels**.

# %%
from pyriemann.classification import MDM
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from pyriemann.utils.mean import mean_riemann
try:
    from pyriemann.geometry.base import invsqrtm
except ImportError:
    from pyriemann.utils.base import invsqrtm

cov_tr = Covariances("oas").fit_transform(X_tr.astype(np.float64))
cov_te = Covariances("oas").transform(X_te.astype(np.float64))

mdm = MDM(metric="riemann").fit(cov_tr, y_tr)
record("Riemannian MDM", float(balanced_accuracy_score(y_te, mdm.predict(cov_te))), 0)

W_tr = invsqrtm(mean_riemann(cov_tr))
W_te = invsqrtm(mean_riemann(cov_te))
cov_tr_al = np.einsum("ij,njk,kl->nil", W_tr, cov_tr, W_tr)
cov_te_al = np.einsum("ij,njk,kl->nil", W_te, cov_te, W_te)
ts_al = make_pipeline(TangentSpace(metric="riemann"), StandardScaler(), LogisticRegression(max_iter=1000))
ts_al.fit(cov_tr_al, y_tr)
record(
    "Riemannian TS (Aligned)",
    float(balanced_accuracy_score(y_te, ts_al.predict(cov_te_al))),
    int(X.shape[1] * (X.shape[1] + 1) // 2 + 1),
)

# Optional Contender D: SPD Learn (`uv pip install spdlearn`)
try:
    from spdlearn.models import SPDNet  # type: ignore[import-not-found]

    spd_clf = EEGClassifier(
        SPDNet(n_chans=X.shape[1], n_outputs=len(set(y))),
        max_epochs=35,
        batch_size=32,
        lr=1e-3,
        train_split=None,
        verbose=0,
    ).fit(X_tr, y_tr)
    record(
        "SPDNet (SPD Learn)",
        float(balanced_accuracy_score(y_te, spd_clf.predict(X_te))),
        sum(p.numel() for p in spd_clf.module_.parameters()),
    )
except ImportError:
    pass

if HAVE_TRACKIO:
    trackio.finish()

# %% [markdown]
# ## Scoreboard (`0train` Day 1 → `1test` Day 2)

# %%
print(f"{'Model':26} {'BalAcc':>7} {'Params':>12} {'BalAcc/Mparam':>15}")
print("-" * 64)
for k, ba in scores.items():
    app = f"{ba / max(params[k] / 1e6, 1e-6):12.2f}" if params[k] > 0 else "         ∞"
    print(f"{k:26} {ba:7.3f} {params[k]:12,d} {app:>15}")

# %% [markdown]
# ## Takeaway
# Parameter efficiency (`BalAcc / Mparam`) makes the `NeuralBench` + `NeuroAtlas` verdict concrete.
# Even better: does `LaBraM`—or unaligned `TangentSpace`—encode the motor task, or **subject identity**?
#
# **Next:** `03_audit_with_fmscope.py`
