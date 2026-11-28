# NeuroTechX DL-EEG Playground (`v2026.0`)

> **A low-friction sandbox to train, benchmark, and *audit* deep learning & foundation models on EEG.**
>
> Community home: **[NeuroTechX](https://neurotechx.org)** · [`neurotechx.org/learn`](https://neurotechx.org/learn) · Lineage (`2017 → 2026`): [`HISTORY.md`](HISTORY.md) & [`MIGRATION.md`](MIGRATION.md)

Originally created at the December 2017 **NeuroTechX Montréal HackNight** at District 3 (preserved in Git tags [`v0.0-epilepsy-workshop-2018`](https://github.com/NeuroTechX/dl-eeg-playground/tree/v0.0-epilepsy-workshop-2018) and [`v0.1-hacknight-2019`](https://github.com/NeuroTechX/dl-eeg-playground/tree/v0.1-hacknight-2019)), `dl-eeg-playground` has been rebuilt from the ground up for the **EEG Foundation Model era**—serving as the executable companion lab to [`NeuroTechX/bci-workshop`](https://github.com/NeuroTechX/bci-workshop) and [`NeuroTechX/ComputationalReviewDLEEG`](https://github.com/NeuroTechX/ComputationalReviewDLEEG).

---

## The Thesis: `train → benchmark → audit → distrust → re-train`

Most EEG deep-learning tutorials stop at *"look, it classifies."* In 2026, three independent lines of evidence show why that is not enough:

1. **Bigger isn't free (`NeuralBench` v0.4 & `NeuroAtlas`).** Meta FAIR's **[NeuralBench](https://github.com/facebookresearch/neuroai)** (36 tasks / 94 datasets) and KU Leuven + MIT's **[NeuroAtlas](https://arxiv.org/abs/2605.14698)** (42 clinical datasets) independently found that 2024–2026 EEG *foundation models* (`LaBraM`, `REVE`, `LUNA`, `CBraMod`, `BIOT`, `BENDR`, `EEGPT`, `NeuroLM`) only **marginally** beat compact task-specific models (`EEGNet`, `pyRiemann`, [`SPD Learn`](https://spdlearn.org))—and often fail to clear generic **time-series foundation models** (`Chronos`, `MOMENT`, `Moirai`) at $100\text{–}1000\times$ higher parameter cost.
2. **High accuracy isn't proof (`FMScope`, `arXiv:2606.06647`).** Frozen EEG foundation models strongly encode **subject identity** (1/f spectral fingerprints, skull/impedance geometry). Whenever subject and label correlate, pooled accuracy becomes an identity mirage.
3. **Deployment breaks offline shortcuts (`WeightWatcher` & `neural-interfaces26`).** Data-free spectral audits ([`emeg-fm`](https://github.com/m9h/emeg-fm)) show 157M-parameter `BENDR` has `68%` under-trained ($\alpha < 2$) weight matrices vs. `4.2%` in 5.8M-parameter `LaBraM`, while the **[2026 EEG/EMG Foundation Challenge](https://neural-interfaces26.github.io/)** exposed how spline montage interpolation (`63-ch` → `32-ch` consumer Emotiv) and non-causal batch normalization fail under real streaming (`B = 1`, `reset_state()`).

---

## Six Hands-On Jupytext Notebooks (`notebooks/`)

Stored as clean-diff [Jupytext](https://jupytext.readthedocs.io/) `.py` percent scripts (`make notebooks` materializes `.ipynb` for Jupyter / Colab / JupyterLite):

| # | Script | What You Run & Audit |
| :-: | :--- | :--- |
| **00** | [`notebooks/00_browser_quickstart.py`](notebooks/00_browser_quickstart.py) | Leak-free Day-1 (`0train`) → Day-2 (`1test`) `EEGNet` vs. 0-parameter `pyRiemann` MDM & Tangent Space |
| **01** | [`notebooks/01_run_a_foundation_model.py`](notebooks/01_run_a_foundation_model.py) | Run pretrained `InterpolatedLaBraM` (`128 ch × 15 s` grid alignment) & inspect all 7 verified HF checkpoints |
| **02** | [`notebooks/02_beat_it_from_scratch.py`](notebooks/02_beat_it_from_scratch.py) | Head-to-head on `BNCI2014_001`: `LaBraM` (`5.8M`) vs. `EEGNet` (`2.6k`) vs. `pyRiemann` + Alignment (`SPD Learn` ready), logged via **Trackio** |
| **03** | [`notebooks/03_audit_with_fmscope.py`](notebooks/03_audit_with_fmscope.py) | Catch subject-identity leakage via `FMScope` (`LEACE` erasure $\Delta$) & watch Riemannian alignment collapse `subject_frac` |
| **04** | [`notebooks/04_weightwatcher_alpha.py`](notebooks/04_weightwatcher_alpha.py) | Rank all 6 `NeuralBench` FMs with **zero EEG data** using `WeightWatcher` HT-SR power-law exponents ($\alpha$) |
| **05** | [`notebooks/05_montage_and_streaming_audit.py`](notebooks/05_montage_and_streaming_audit.py) | **2026 Challenge Post-Mortem:** Zero-shot montage drop (`22 → 8 → 4 ch`) & causal `B=1` streaming vs. transductive peeking |

> **Evaluation prerequisite:** New to `scikit-learn` `Pipeline`s or non-i.i.d. (`GroupKFold` / session-blocked) validation? Start with the free **[Inria / Probabl scikit-learn MOOC](https://inria.github.io/scikit-learn-mooc/)** and **[Probabl Certification](https://certification.probabl.ai/)**.

---

## Live Spaces & The Audited Leaderboard (`spaces/`)

* **Audited Leaderboard (`spaces/leaderboard/`):** Reports leak-free Cross-Session (`0train → 1test`) and Cross-Subject (`LOSO`) Balanced Accuracy **strictly alongside** WeightWatcher ($\bar{\alpha}$, `% α < 2`) and `FMScope` (`identity_frac`, `erasure_delta`). Enforced in CI by [`.github/workflows/audit-gate.yml`](.github/workflows/audit-gate.yml)—**no audit columns, no leaderboard listing**.
* **Live Demo (`spaces/demo/`):** Interactive Gradio + ZeroGPU app running `InterpolatedLaBraM` across `4–32` channels right next to its spectral & identity audit card.

---

## Quickstart (`uv`, Python 3.11+)

```bash
git clone https://github.com/NeuroTechX/dl-eeg-playground.git
cd dl-eeg-playground

# Install Tier-1 core + classical/Riemannian + audit extras
uv venv && uv pip install -e ".[classical,audit,dev]"

# Materialize .ipynb notebooks, verify HF checkpoints, and run the audit + test suite
uv run make notebooks
uv run python scripts/validate_leaderboard.py
uv run pytest -v
```

---

## License

Released under the [MIT License](LICENSE). Built on `braindecode`, `moabb`, `pyRiemann`, `SPD Learn`, `facebookresearch/neuroai` (`MIT`), `fmscope` (`MIT`), and `emeg-fm` (`MIT`).
