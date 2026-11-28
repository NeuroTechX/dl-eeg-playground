# ---
# jupyter:
#   jupytext:
#     formats: py:percent,ipynb
# ---

# %% [markdown]
# # 01 · Run a 2026 EEG foundation model (`InterpolatedLaBraM`)
#
# We load a pretrained EEG foundation model (FM) and extract frozen representations from raw
# windows—no training required.
#
# The non-obvious systems trap (why naive copy-paste tutorials crash): **`LaBraM` is a fixed-grid
# model** (`128 channels × 15 s @ 200 Hz = 3,000 samples`). You cannot feed it a 22-channel,
# 4-second motor-imagery trial directly. `braindecode`'s `InterpolatedLaBraM` handles the
# *channel* mismatch via 3D spline/spatial interpolation; our `_eegfm` helper handles the *time*
# mismatch (`250 Hz → 200 Hz` resampling + honest symmetric padding into the 15 s window).
#
# ### Verified 2026 EEG Foundation Models (`NeuralBench` v0.4 & `NeuroAtlas`)
#
# | FM | HuggingFace Repo | Params | WW α-mean | % α < 2 | Access |
# | :--- | :--- | ---: | ---: | ---: | :--- |
# | **LaBraM** | `braindecode/labram-pretrained` | 5.8 M | 3.76 | **4.2%** | Open |
# | **LUNA** | `PulpBio/LUNA` | 40.5 M | **3.93** | 10.4% | Open (standalone) |
# | **REVE** | `brain-bzh/reve-base` | 69.2 M | 3.61 | 5.6% | **Gated** (accept RUA) |
# | **CBraMod** | `braindecode/cbramod-pretrained` | 4.9 M | 3.32 | 26.7% | Open |
# | **BIOT** | `braindecode/biot-pretrained-six-datasets-18chs` | 3.2 M | 2.48 | 44.0% | Open |
# | **BENDR** | `braindecode/braindecode-bendr` | **157.0 M** | **2.10** | **68.0%** | Open |
# | **ZUNA** | `mhough/zuna-base` | — | — | — | Open |
#
# > Note: `safetensors` **must** be installed (`braindecode` raises `NameError` without it).

# %%
# %pip install braindecode huggingface-hub safetensors mne

# %%
import pathlib
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path.cwd()))
from _eegfm import BNCI_22_CHANNELS, load_labram_extractor

embed = load_labram_extractor(BNCI_22_CHANNELS, device="cpu")
print(f"InterpolatedLaBraM ready · {embed.n_params / 1e6:.2f}M parameters")

# %% [markdown]
# ## Feed raw trials at their native sampling rate (`250 Hz`, `4.0 s`)

# %%
native_sfreq = 250.0
trial_seconds = 4
X_demo = np.random.randn(5, len(BNCI_22_CHANNELS), int(native_sfreq * trial_seconds)).astype("float32")

emb = embed(X_demo, sfreq_in=native_sfreq)
print("Input :", X_demo.shape, f"@ {native_sfreq:.0f} Hz")
print("Output:", emb.shape, " <- frozen (B, D) representation ready for linear probing & FMScope auditing")

# %% [markdown]
# **Next:** `02_beat_it_from_scratch.py` — does 5.8M pretrained parameters actually beat 2.6k scratch parameters or 0-parameter Riemannian geometry?
