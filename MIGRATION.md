# Migration Guide: `v0.1-hacknight-2019` → `v2026.0`

The original 2017–2019 Montréal HackNight codebase (Anaconda + Python 3.5, pre-skorch `Braindecode`, BNCI `.mat` files in `BBCIData/`, and manual Colab-to-Drive notebooks) is **preserved intact in Git tag [`v0.1-hacknight-2019`](https://github.com/NeuroTechX/dl-eeg-playground/tree/v0.1-hacknight-2019)** (and [`v0.0-epilepsy-workshop-2018`](https://github.com/NeuroTechX/dl-eeg-playground/tree/v0.0-epilepsy-workshop-2018)).

Rather than abandoning `NeuroTechX/dl-eeg-playground` into an archived redirect, `v2026.0` modernizes the repository **in place** while keeping all historical commits and tags reachable via `git checkout v0.1-hacknight-2019`. See [`HISTORY.md`](HISTORY.md) for full contributor provenance.

## What Happened to Every 2018–2019 Component

| `v0.1-hacknight-2019` Path | Fate in `v2026.0` | Why |
| :--- | :--- | :--- |
| `brainDecode/*` BNCI motor-imagery notebooks | **Superseded** by `notebooks/00–02` (`session`- & `subject`-aware splits) | `Braindecode` 1.5+ is natively `scikit-learn`-compatible and ships pretrained FM loaders (`InterpolatedLaBraM`, etc.) |
| `brainDecode/towardMoabbIntegration/*` | **Shipped upstream** | Native `Braindecode` $\leftrightarrow$ `MOABB` integration shipped upstream years ago |
| `brainDecodeSKLearnWrapper/` | **Removed** (preserved in tag) | Replaced by `braindecode.EEGClassifier` |
| `pyRiemann/pyRiemann.ipynb` | **Upgraded** in `notebooks/00`, `02`, `03` & `leaderboard.csv` | Spatial covariance (`pyRiemann` MDM / Tangent Space + Riemannian alignment + `SPD Learn`) remains the essential baseline every FM must clear |
| `colab-utils/` (Download-to-Drive) | **Removed** (preserved in tag) | Replaced by zero-Drive MOABB / EEGDash / NeuralFetch caching and JupyterLite |
| `DL-EEG Workshops/Epilepsy/*` (Bonn, CHB-MIT, TUH LSTMs) | **Tagged** (`v0.0-epilepsy-workshop-2018`) | Clinical EEG benchmarking now routes through `NeuralBench` / `NeuroAtlas` clinical metrics (sensitivity @ fixed false-alarm rate) |
| `README.md` SETUP (Anaconda + Python 3.5) | **Replaced** | `uv` + Python 3.11/3.12 (`pyproject.toml`) + Jupytext `.py` notebooks + CI `audit-gate` |
