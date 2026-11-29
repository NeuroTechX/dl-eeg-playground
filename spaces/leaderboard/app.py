"""DL-EEG Playground · Audited Leaderboard Space.

Displays Cross-Session (`0train -> 1test`) and Cross-Subject (`LOSO`) Balanced Accuracy
strictly alongside WeightWatcher spectral quality (`alpha_mean`, `pct_alpha_lt2`) and
FMScope multi-subject identity-leakage diagnostics (`identity_frac`, `erasure_delta`).
"""

from __future__ import annotations

from pathlib import Path

import gradio as gr
import pandas as pd

try:
    from gradio_leaderboard import Leaderboard  # type: ignore[import-not-found]

    HAVE_LB = True
except Exception:
    HAVE_LB = False

CSV = Path(__file__).parent / "leaderboard.csv"

INTRO = """
# NeuroTechX DL-EEG Playground — Audited Leaderboard

Accuracy is never shown alone. Every scored row must pass `.github/workflows/audit-gate.yml`:

- **`cross_session_ba` / `loso_ba`** — Leak-free Day-1→Day-2 (`0train`→`1test`) and Leave-One-Subject-Out Balanced Accuracy on `BNCI2014_001-LR`.
- **`alpha_mean` / `pct_alpha_lt2`** — Data-free WeightWatcher HT-SR spectral health (`α ∈ [2, 6]` well-trained; high `% α < 2` = under-trained layers).
- **`identity_frac` / `erasure_delta`** — `FMScope` multi-subject identity variance fraction (`↓` better) and LEACE linear subject-erasure Δ (`< 0` flags identity-label confounding).
"""

with gr.Blocks(title="NeuroTechX · Audited EEG-FM Leaderboard") as demo:
    gr.Markdown(INTRO)
    df = pd.read_csv(CSV)
    if HAVE_LB:
        Leaderboard(value=df, search_columns=["model", "category", "task"])
    else:
        gr.Dataframe(value=df, interactive=False)

if __name__ == "__main__":
    demo.launch()
