"""DL-EEG Playground · Live Demo Space (Gradio + ZeroGPU).

Feeds an arbitrary `(n_channels, seconds)` synthetic or uploaded window through
`InterpolatedLaBraM` (handling channel spline interpolation + 15s grid alignment cleanly!)
and displays the output embedding right next to the model's empirical WeightWatcher α
and FMScope subject-identity audit numbers.
"""

from __future__ import annotations

import gradio as gr
import numpy as np

try:
    import spaces  # type: ignore[import-not-found]

    GPU = spaces.GPU
except Exception:

    def GPU(fn=None, **_):  # type: ignore[misc]
        return fn if fn else (lambda f: f)


STANDARD_CHANNELS = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC1", "FC2", "FC6",
    "T7", "C3", "Cz", "C4", "T8", "CP5", "CP1", "CP2", "CP6", "P7", "P3",
    "Pz", "P4", "P8", "PO7", "PO3", "POz", "PO4", "PO8", "O1", "Oz", "O2",
]

# Precomputed audit lookup (from `m9h/emeg-fm` WeightWatcher + BNCI2014_001 FMScope runs)
AUDIT = {
    "LaBraM":  {"repo": "braindecode/labram-pretrained",                  "params_m": 5.8,   "alpha_mean": 3.76, "pct_alpha_lt2": 4.2,  "identity_frac": 0.063},
    "LUNA":    {"repo": "PulpBio/LUNA",                                   "params_m": 40.5,  "alpha_mean": 3.93, "pct_alpha_lt2": 10.4, "identity_frac": None},
    "REVE":    {"repo": "brain-bzh/reve-base (gated)",                    "params_m": 69.2,  "alpha_mean": 3.61, "pct_alpha_lt2": 5.6,  "identity_frac": None},
    "CBraMod": {"repo": "braindecode/cbramod-pretrained",                 "params_m": 4.9,   "alpha_mean": 3.32, "pct_alpha_lt2": 26.7, "identity_frac": None},
    "BIOT":    {"repo": "braindecode/biot-pretrained-six-datasets-18chs", "params_m": 3.2,   "alpha_mean": 2.48, "pct_alpha_lt2": 44.0, "identity_frac": None},
    "BENDR":   {"repo": "braindecode/braindecode-bendr",                  "params_m": 157.0, "alpha_mean": 2.10, "pct_alpha_lt2": 68.0, "identity_frac": None},
}

_extractors: dict[tuple[str, int], object] = {}


def _get_labram(n_channels: int):
    key = ("LaBraM", n_channels)
    if key not in _extractors:
        import mne
        from braindecode.models import InterpolatedLaBraM

        ch_names = STANDARD_CHANNELS[:n_channels]
        info = mne.create_info(ch_names, sfreq=200.0, ch_types="eeg")
        info.set_montage("standard_1020", on_missing="warn")
        _extractors[key] = InterpolatedLaBraM.from_pretrained(
            "braindecode/labram-pretrained",
            chs_info=info["chs"],
            n_times=3000,
            sfreq=200.0,
            n_outputs=0,
        ).eval()
    return _extractors[key]


@GPU
def run(model_name: str, n_channels: int, seconds: float) -> tuple[str, str]:
    import torch

    a = AUDIT[model_name]
    n_ch = min(int(n_channels), len(STANDARD_CHANNELS))
    n_samples = int(200 * seconds)
    pad = max(0, 3000 - n_samples)
    x = np.random.randn(1, n_ch, n_samples).astype(np.float32)
    x_grid = np.pad(x, ((0, 0), (0, 0), (pad // 2, pad - pad // 2)))[:, :, :3000]

    if model_name == "LaBraM":
        model = _get_labram(n_ch)
        with torch.no_grad():
            feats = model(torch.from_numpy(x_grid))
        pred = f"**Live `InterpolatedLaBraM` forward pass:** `({1}, {n_ch}, {n_samples})` → `{tuple(feats.shape)}`"
    else:
        pred = (
            f"**Audit lookup for `{model_name}` (`{a['repo']}`, `{a['params_m']}M` params):** "
            f"use `notebooks/01`–`04` locally to run full forward/probe extraction."
        )

    id_str = f"{a['identity_frac']:.3f}" if a["identity_frac"] is not None else "pending multi-subject run"
    audit_md = (
        f"### Audit Card — `{model_name}` ({a['params_m']}M params)\n"
        f"- **WeightWatcher α-mean** (`∈ [2, 6]` healthy): `{a['alpha_mean']}`\n"
        f"- **% Under-trained layers (`α < 2`)**: `{a['pct_alpha_lt2']}%`\n"
        f"- **FMScope subject-identity variance fraction (`↓` better)**: `{id_str}`\n"
    )
    return pred, audit_md


with gr.Blocks(title="NeuroTechX · DL-EEG Playground Demo") as demo:
    gr.Markdown(
        "# NeuroTechX DL-EEG Playground — Audited FM Demo\n"
        "Run a window through an EEG foundation model (`InterpolatedLaBraM`) and inspect its "
        "**WeightWatcher α** and **FMScope identity-leakage** card side by side."
    )
    with gr.Row():
        model_in = gr.Dropdown(list(AUDIT), value="LaBraM", label="Foundation model")
        ch_in = gr.Slider(4, len(STANDARD_CHANNELS), value=22, step=1, label="EEG channels (10-20)")
        sec_in = gr.Slider(1, 15, value=4, step=1, label="Window length (s)")
    go = gr.Button("Run & Inspect Audit Card", variant="primary")
    pred_out = gr.Markdown()
    audit_out = gr.Markdown()
    go.click(run, [model_in, ch_in, sec_in], [pred_out, audit_out])

if __name__ == "__main__":
    demo.launch()
