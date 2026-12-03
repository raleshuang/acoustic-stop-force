# Estimating Stop Force in a Compliant Fixture From a Single Microphone: Learned Priors, Calibrated Mechanics, and Hybrid Regimes

**Author:** Haoting Huang (The Hong Kong Polytechnic University, `24101421d@connect.polyu.hk`)

Simulation, calibration, model training, and evaluation code for *"Estimating Stop Force in a Compliant Fixture From a Single Microphone: Learned Priors, Calibrated Mechanics, and Hybrid Regimes"* (*IEEE Sensors Journal* submission).

---

## Overview

Verifying workpiece seating against a compliant fixture locator typically requires embedding a dedicated strain or piezoelectric force sensor into each stop. Using a coupled mechanical-acoustic simulation across **4,096 held-out scenarios** (12,288 presses per condition), this repository studies how accurately a single passive microphone—excited simultaneously by an active robot pusher and a compliant stop—recovers full stop-force histories alongside 100 Hz encoder kinematics:

- **E1 (In-Distribution Accuracy & Attribution):** Offline cosine-scheduled Audio TCN (`0.2773%` curve NRMSE), Causal Zero-Look-Ahead TCN (`0.4754%`), calibrated 100 Hz vs. 1 kHz contact-mechanics deconvolution (`80.36%` of the 100 Hz-to-(1 kHz+prior) reduction comes from encoder sampling rate), Multimodal TCN (`0.1601%`), and a compact **71,665-parameter Hybrid Residual Estimator** (`0.0395%` curve NRMSE / `0.3241 mN` peak MAE—an **11.5x** error reduction over 100 Hz mechanics using standard 100 Hz feedback).
- **E2 (Physical Observability):** Analytical and empirical evaluation showing that zero-sum acoustic impulse responses render static equilibrium preloads unobservable from sound alone (`42.0851%` Audio TCN NRMSE), whereas absolute 100 Hz compression restores scale without test-time preload or stiffness labels (`0.5617%` mechanics; `0.4635%` Multimodal TCN).
- **E3 & E4 (Out-of-Distribution Duality):** Hybrid achieves the lowest error across all unseen pusher-waveform benchmarks (e.g., `0.8057%` vs. `56.1559%` Audio TCN on trapezoidal holds), whereas nominal-only Audio TCN halves curve error relative to uncalibrated mechanics under unseen modal shifts (`5.4858%` vs. `11.3684%` at `+10%` shift).
- **E5 (Joint Acoustic & Encoder Noise):** Three-regime crossover across `40–10 dB` audio SNR paired with `5 um` RMS 100 Hz encoder noise.

---

## Repository Layout

```text
├── data/
│   └── contact_response_20261006/manifest.json          # Initial 160 training scenario parameters
├── runs/
│   ├── contact_response_20261006/                       # Coupled 32 kHz mechanical-acoustic simulator
│   ├── audio_only_from_scratch_20261116/                # Base TCN architecture & four-term composite MSE loss
│   ├── contact_mechanics_dual_frequency_4096/           # Modal acoustic calibration & 100 Hz / 1 kHz solvers
│   └── stop_force_revision/
│       ├── cases.py                                     # Scenario splits, E1-E5 waveforms, shifts & SNR noise
│       ├── mechanics.py                                 # Calibrated contact-mechanics inverse solver
│       ├── networks.py                                  # Offline, Causal streaming, Multimodal & Hybrid TCNs
│       ├── run.py                                       # Training & evaluation entry point
│       ├── check.py                                     # Physics, observability, SNR & streaming unit checks
│       └── formal/
│           ├── PAPER_SLOTS.csv, E1_slots.csv..E5_slots.csv
│           ├── models/*.pt                              # Pretrained checkpoints across E1-E5
│           ├── scores/*.npz                             # Per-scenario test scores (N=4,096)
│           └── baseline_scores/*.npz                    # Fixed-LR baseline per-scenario test scores
└── paper/
    ├── build_final_figures.py                           # Paired bootstrap CIs & figure generation script
    ├── final_verified_stats.json                        # Paired bootstrap 95% confidence intervals
    └── ieee_sensors_submission/                         # Manuscript LaTeX source, tables, figures & PDF
```

---

## Quick Start

### 1. Requirements

Python 3.10+ (CPU or CUDA GPU):

```bash
pip install -r requirements.txt
```

### 2. Physics & Streaming Checks

Run unit checks for split sizes, zero-sum preload invariance, SNR scaling, 0–40 ms masking, and Causal TCN streaming equivalence:

```bash
python runs/stop_force_revision/check.py
```

### 3. Bootstrap Confidence Intervals & Figures

Recompute the 20,000-draw paired scenario bootstrap 95% confidence intervals across all 4,096 test scenarios and regenerate `paper/fig1_fixture_overview.pdf` and `paper/fig3_regime_analysis.pdf`:

```bash
python paper/build_final_figures.py
```

### 4. Quick Smoke Run

Run a short end-to-end test (waveform synthesis, mechanics inversion, 1-epoch TCN training, and scoring across `E1`–`E5`, writing to `runs/stop_force_revision/smoke/`):

```bash
python runs/stop_force_revision/run.py all --smoke
```

### 5. Full Evaluation or Retraining

Evaluate individual suites (`E1`, `E2`, `E3`, `E4`, `E5`) or `all` across the 4,096 test scenarios. Raw simulated waveform arrays are generated deterministically on the fly by `run.py` rather than stored in Git due to file size; pretrained weights in `runs/stop_force_revision/formal/models/` are loaded automatically (remove `formal/models/*.pt` to retrain from scratch):

```bash
python runs/stop_force_revision/run.py E1
python runs/stop_force_revision/run.py all
```

---

## Citation

```bibtex
@article{huang_stopforce,
  author  = {Huang, Haoting},
  title   = {Estimating Stop Force in a Compliant Fixture From a Single Microphone: Learned Priors, Calibrated Mechanics, and Hybrid Regimes},
  journal = {IEEE Sensors Journal},
  note    = {Submitted manuscript}
}
```

## License

Released under the [MIT License](LICENSE).
