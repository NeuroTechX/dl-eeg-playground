# ---
# jupyter:
#   jupytext:
#     formats: py:percent,ipynb
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # 00 · Browser quickstart — leak-free EEGNet vs. Riemannian geometry
#
# Goal: in two minutes on CPU (JupyterLite, Colab, or a laptop), train a compact deep convnet
# (`EEGNet`) on Motor Imagery **with a true cross-session split** (`0train` Day 1 → `1test` Day 2)
# and compare it against a **0-parameter Riemannian geometry baseline (`pyRiemann`)**.
#
# Why cross-session instead of `train_test_split(X, y)`?
# Mixing trials from the same recording session across train and test leaks electrode-impedance
# and 1/f drift baselines (see the free [Inria/Probabl scikit-learn MOOC](https://inria.github.io/scikit-learn-mooc/)
# on non-i.i.d. evaluation). Always split along `meta["session"]` or `meta["subject"]`.

# %%
# In JupyterLite, uncomment to install into the browser kernel:
# %pip install braindecode mne moabb pyriemann

# %% [markdown]
# ## 1. Load Subject 1 of `BNCI2014_001` via MOABB (2 sessions, 22 channels)

# %%
import pathlib
import sys
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, str(pathlib.Path.cwd()))
from _eegfm import split_by_session

from moabb.datasets import BNCI2014_001
from moabb.paradigms import LeftRightImagery

paradigm = LeftRightImagery()  # binary: left vs. right hand motor imagery
X, y_raw, meta = paradigm.get_data(dataset=BNCI2014_001(), subjects=[1])
X = X.astype(np.float32)
y = LabelEncoder().fit_transform(y_raw)

X_tr, X_te, y_tr, y_te = split_by_session(X, y, meta)
print(f"Train (`0train` Day 1): {X_tr.shape} | Held-out Test (`1test` Day 2): {X_te.shape}")

# %% [markdown]
# ## 2. Train `EEGNet` from scratch (`braindecode`, ~2.6k parameters)

# %%
import torch
from braindecode import EEGClassifier
from braindecode.models import EEGNet
from skorch.callbacks import LRScheduler

n_chans, n_times = X_tr.shape[1], X_tr.shape[2]
clf = EEGClassifier(
    EEGNet(n_chans=n_chans, n_outputs=len(set(y)), n_times=n_times),
    optimizer=torch.optim.AdamW,
    optimizer__weight_decay=1e-2,
    lr=1e-3,
    max_epochs=50,
    batch_size=32,
    train_split=None,
    callbacks=[("lr", LRScheduler("CosineAnnealingLR", T_max=50))],
)
clf.fit(X_tr, y_tr)
eegnet_ba = balanced_accuracy_score(y_te, clf.predict(X_te))
n_params = sum(p.numel() for p in clf.module_.parameters())
print(f"EEGNet ({n_params:,} params) cross-session Balanced Accuracy: {eegnet_ba:.3f}")

# %% [markdown]
# ## 3. The classical bar: `pyRiemann` MDM (0 learned weights) & Tangent Space
# Before trusting any deep net—let alone a 100M-parameter foundation model—check spatial
# covariance geometry on the Symmetric Positive Definite (SPD) manifold (and see [`SPD Learn`](https://spdlearn.org)
# for deep SPD layers!).

# %%
from pyriemann.classification import MDM
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

mdm = make_pipeline(Covariances("oas"), MDM(metric="riemann")).fit(X_tr, y_tr)
ts_lr = make_pipeline(
    Covariances("oas"), TangentSpace(metric="riemann"), StandardScaler(), LogisticRegression(max_iter=1000)
).fit(X_tr, y_tr)

print(f"Riemannian MDM (0 params)       cross-session Balanced Accuracy: {balanced_accuracy_score(y_te, mdm.predict(X_te)):.3f}")
print(f"Riemannian TangentSpace + LogReg cross-session Balanced Accuracy: {balanced_accuracy_score(y_te, ts_lr.predict(X_te)):.3f}")

# %% [markdown]
# ## Takeaway
# On true Day-1 → Day-2 cross-session decoding, zero-weight `Riemannian MDM` and linear
# `TangentSpace` routinely tie or beat convnets trained from scratch. Hold onto that baseline—in
# **Notebook 02** we put a **5.8M-parameter EEG Foundation Model (`LaBraM`)** against the exact same bar.
#
# **Next:** `01_run_a_foundation_model.py`
