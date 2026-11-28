# History & Provenance of `NeuroTechX/dl-eeg-playground` (2017 → 2026)

Every historical iteration of `dl-eeg-playground` is preserved in Git tags so contributors and historians can inspect the exact notebooks from the early Montréal HackNights alongside the 2026 rebuild:

```bash
git tag -l
# v0.0-epilepsy-workshop-2018   (2018-07-27, commit 89f5f3e)
# v0.1-hacknight-2019           (2019-01-17, commit fa6ed28)
```

---

## Era 1 — Montréal HackNights @ District 3 (`v0.0` – `v0.1`, Dec 2017 – Jan 2019)

* **Origin:** Started on December 1, 2017 (`66eaa56`) at the bi-weekly **NeuroTechX Montréal HackNight** at **District 3 Innovation Center** (Concordia University).
* **Core Contributors:** **Yannick Roy**, **Frédéric Simard** (`fred-simard` / `atom2626`), **Sydney Swaine-Simon**, **Naoto Hieda** (`micuat`), **Arna Ghosh** (`arnaghosh`), **Justin Harris** (`juharris`), **Étienne Boucher**, and **Eamon** (`eegan`).
* **What It Built & Catalyzed:**
  1. **First side-by-side `Braindecode` vs. `pyRiemann` benchmarks (`ee3ea05`, Feb 2018):** Tested whether early PyTorch `0.4` convnets actually beat spatial-covariance Riemannian geometry on small BNCI Motor Imagery sets—establishing the skeptical classical-baseline instinct that still anchors this repo today.
  2. **Early Google Colab + PyTorch EEG workflows (`2665466`, Mar 2018):** Pioneered browser-hosted GPU EEG notebooks before `moabb` and Hugging Face existed.
  3. **Epilepsy DL-EEG Workshops (`05817d1` – `89f5f3e`, Jul 2018; tag `v0.0-epilepsy-workshop-2018`):** Hands-on seizure-detection workshops across Bonn University, CHB-MIT, and Temple University Hospital (TUH) EEG datasets.
  4. **`Braindecode` $\leftrightarrow$ `MOABB` wrappers & cross-subject transfer (`18cf350` – `fa6ed28`, Dec 2018 – Jan 2019; tag `v0.1-hacknight-2019`):** Prototyped `scikit-learn` wrappers for `Braindecode` and two-stage leave-subjects-out / "vehicle subject" transfer learning.
  5. **Direct link to Roy et al. (2019):** The literature curation linked here (`arnaghosh/DL-neuro_Papers`) fed into the landmark NeuroTechX / Montréal community systematic review:
     > Roy, Y., Banville, H., Albuquerque, I., Gramfort, A., Falk, T. H., & Faubert, J. (2019). *Deep learning-based electroencephalography analysis: a systematic review.* Journal of Neural Engineering, 16(5), 051001.

---

## Why the 2019 Stack Retired (2020 – 2025)

Every infrastructure gap that `v0.1-hacknight-2019` had to work around manually was solved upstream by the open-source neurotech community:

* `Braindecode` became natively `scikit-learn`-compatible (`EEGClassifier`) and added pretrained Foundation Model loaders (`InterpolatedLaBraM`, `InterpolatedBENDR`, `InterpolatedBIOT`, `REVE`, `CBraMod`).
* `NeuroTechX/moabb` integrated deep learning, Riemannian geometry (`pyRiemann`), and geometric deep learning (`SPD Learn`) into unified within-session, cross-session, and cross-subject evaluations.
* `EEGDash` and Meta FAIR's `NeuralFetch` / `NeuralSet` replaced manual `.mat` Google Drive downloads with BIDS/cloud streaming across 700+ datasets.

---

## Era 2 — The Audited EEG Foundation Model Playground (`v2026.0`, 2026)

By 2026, the central problem in deep learning for EEG flipped from *"how do I get PyTorch to run on an `.edf` file?"* to **"can I trust a 100-million-parameter EEG Foundation Model's benchmark score?"**

Three independent 2026 efforts exposed the gap:

1. **Meta FAIR's `NeuralBench` (`facebookresearch/neuroai`, v0.4.0)** and **KU Leuven + MIT's `NeuroAtlas` (`arXiv:2605.14698`)** showed across dozens of datasets that current EEG foundation models (`LaBraM`, `REVE`, `LUNA`, `CBraMod`, `BIOT`, `BENDR`, `EEGPT`, `NeuroLM`) only marginally edge out tiny task-specific models (`EEGNet`, `pyRiemann`, `SPD Learn`)—and often fail to beat generic time-series foundation models (`Chronos`, `MOMENT`, `Moirai`).
2. **FMScope (*The Identity Trap in EEG Foundation Models*, `arXiv:2606.06647`)** demonstrated that frozen EEG FMs heavily encode **subject identity** (via 1/f spectral fingerprints and electrode impedance patterns), inflating scores whenever subject and label are coupled.
3. **Heavy-Tailed Self-Regularization (`WeightWatcher`, `emeg-fm`)** and the **2026 EEG/EMG Foundation Challenge (`neural-interfaces26`)** revealed huge disparities in pretraining conditioning (e.g., 157M-parameter `BENDR` having `68%` under-trained $\alpha < 2$ matrices vs. 5.8M-parameter `LaBraM` at `4.2%`), montage-interpolation degradation (`63-ch` $\rightarrow$ `32-ch` consumer EEG), and batch-norm peeking in streaming BCI.

`dl-eeg-playground` v2026 carries the 2018 Montréal HackNight spirit into the Foundation Model era as **NeuroTechX's executable reality check (`train → benchmark → audit → distrust → re-train`)** and companion lab to [`NeuroTechX/ComputationalReviewDLEEG`](https://github.com/NeuroTechX/ComputationalReviewDLEEG) and [`NeuroTechX/bci-workshop`](https://github.com/NeuroTechX/bci-workshop).
