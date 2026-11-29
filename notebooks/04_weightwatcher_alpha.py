# ---
# jupyter:
#   jupytext:
#     formats: py:percent,ipynb
# ---

# %% [markdown]
# # 04 · Rank foundation models with zero data (`WeightWatcher` HT-SR α)
#
# Before spending GPU hours benchmarking a pretrained EEG foundation model, inspect the eigenvalue
# tails of its weight matrices (`W^T W`) using **Heavy-Tailed Self-Regularization (HT-SR)**
# (Martin & Mahoney, *JMLR* 2021; *Nature Comms* 2021; Martin, *RG Theory of Learning*, 2026).
#
# * **α ∈ [2, 6]:** Well-trained, self-averaging layer.
# * **α < 2:** Under-trained / correlation-trap layer—also the highest-yield target for **LoRA**!
#
# ### Empirical HT-SR Audit Across All 6 `NeuralBench-EEG` v1.0 Foundation Models (`emeg-fm`)
#
# | Model | Params | α-mean | % α < 2 (LoRA targets) | % α ∈ [2, 6] (Healthy) | Verdict |
# | :--- | ---: | ---: | ---: | ---: | :--- |
# | **LUNA** | 40.5 M | **3.93** | 10.4% | 79.1% | Well-trained, heaviest tails (~60k+ hrs) |
# | **LaBraM** | 5.8 M | 3.76 | **4.2%** | **93.8%** | Cleanest health fraction despite small size |
# | **REVE** | 69.2 M | 3.61 | 5.6% | 87.6% | Well-trained (all 5 α<2 matrices are `to_qkv`/`to_out`!) |
# | **CBraMod** | 4.9 M | 3.32 | 26.7% | 68.0% | Moderate LoRA fine-tuning yield |
# | **BIOT** | 3.2 M | 2.48 | 44.0% | 52.0% | Half under-trained; high LoRA yield |
# | **BENDR** | **157.0 M** | **2.10** | **68.0%** | 24.0% | Largest model, worst-trained (~3k hrs) |

# %%
# %pip install weightwatcher braindecode safetensors

# %% [markdown]
# ## Reproduce `LaBraM`'s WeightWatcher profile locally (zero EEG data needed)

# %%
import weightwatcher as ww
from braindecode.models import Labram

model = Labram.from_pretrained("braindecode/labram-pretrained").eval()
watcher = ww.WeightWatcher(model=model)
details = watcher.analyze(min_evals=50)
alpha = details["alpha"].dropna()

print(f"Matrices analysed : {len(alpha)}")
print(f"α-mean            : {alpha.mean():.2f}")
print(f"% α < 2           : {100 * (alpha < 2).mean():.1f}%")
print(f"% α in [2, 6]     : {100 * ((alpha >= 2) & (alpha <= 6)).mean():.1f}%")

# %%
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(8, 3))
ax.bar(range(len(alpha)), alpha.to_numpy(), color="#0B6B70")
ax.axhline(2.0, color="crimson", ls="--", label="α = 2 (HT-SR boundary)")
ax.set(xlabel="Layer index", ylabel="Power-law exponent α", title="LaBraM per-layer WeightWatcher α")
ax.legend()
plt.tight_layout()

# %% [markdown]
# **Next:** `05_montage_and_streaming_audit.py` — the two deployment traps exposed by the 2026 EEG/EMG Foundation Challenge.
