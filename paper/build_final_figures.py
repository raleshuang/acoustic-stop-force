"""Compute paired bootstrap confidence intervals and generate Figures 1 and 3.

Outputs:
  - paper/final_verified_stats.json
  - paper/fig1_fixture_overview.pdf
  - paper/fig3_regime_analysis.pdf
"""
from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import patches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REV = ROOT / "runs" / "stop_force_revision"
FORMAL = REV / "formal"
SCORES = FORMAL / "scores"
CONTROLS = FORMAL / "baseline_scores"
PAPER = ROOT / "paper"
SCALE = 0.7221055626869202
SEEDS_5 = tuple(range(2026111601, 2026111606))
SEEDS_3 = tuple(range(2026111601, 2026111604))

sys.path.insert(0, str(REV))
import cases  # noqa: E402


def load_paper_slots() -> dict[str, dict]:
    rows = {}
    with (FORMAL / "PAPER_SLOTS.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            rows[r["slot"]] = {
                **r,
                "mean_val": float(r["mean"]),
                "sd_val": None if r["seed_sd"] == "" else float(r["seed_sd"]),
            }
    assert len(rows) == 143, f"Expected 143 rows in PAPER_SLOTS.csv, got {len(rows)}"

    # Cross-check E1..E5_slots.csv exact agreement
    for g in ("E1", "E2", "E3", "E4", "E5"):
        with (FORMAL / f"{g}_slots.csv").open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                s = r["slot"]
                assert math.isclose(float(r["mean"]), rows[s]["mean_val"], rel_tol=1e-12, abs_tol=1e-12), s
                if r["seed_sd"] != "":
                    assert math.isclose(float(r["seed_sd"]), rows[s]["sd_val"], rel_tol=1e-12, abs_tol=1e-12), s
    return rows


def load_scene_errors(kind: str, protocol: str, case: str, seeds: tuple[int, ...]) -> np.ndarray:
    """Return per-scene error matrix (4096, 3) averaged across registered seeds."""
    arrs = []
    for seed in seeds:
        path = SCORES / f"{kind}_{protocol}_{case}_{seed}.npz"
        with np.load(path, allow_pickle=False) as z:
            assert np.array_equal(z["group"], np.arange(400000, 404096)), path
            assert list(z["metrics"]) == ["NRMSE_pct", "peak_MAE_mN", "delta_NRMSE_pct"]
            arrs.append(z["errors"].astype(np.float64))
    return np.mean(arrs, axis=0)


def load_legacy_audio_scene_errors(case: str) -> np.ndarray:
    arrs = []
    for seed in SEEDS_3:
        path = CONTROLS / f"legacy_fixed_lr_audio_{case}_{seed}.npz"
        with np.load(path, allow_pickle=False) as z:
            assert np.array_equal(z["group"], np.arange(400000, 404096)), path
            arrs.append(z["errors"].astype(np.float64))
    return np.mean(arrs, axis=0)


def compute_verified_stats(slots: dict[str, dict]) -> dict:
    # Pre-generate 20,000 paired scenario bootstrap indices in chunks so all comparisons share the exact same draws
    rng = np.random.default_rng(20261126)
    n_scenes = 4096
    n_draws = 20000
    chunk_size = 2000
    draw_chunks = [rng.integers(0, n_scenes, size=(chunk_size, n_scenes), dtype=np.int32) for _ in range(n_draws // chunk_size)]

    def contrast(name: str, ref_arr: np.ndarray, new_arr: np.ndarray, metric_idx: int) -> dict:
        a = ref_arr[:, metric_idx]
        b = new_arr[:, metric_idx]
        ma = float(a.mean())
        mb = float(b.mean())
        abs_diff = ma - mb
        rel_red = 100.0 * (ma - mb) / ma
        boot_abs = []
        boot_rel = []
        for idx in draw_chunks:
            ba = a[idx].mean(axis=1)
            bb = b[idx].mean(axis=1)
            boot_abs.append(ba - bb)
            boot_rel.append(100.0 * (ba - bb) / ba)
        abs_all = np.concatenate(boot_abs)
        rel_all = np.concatenate(boot_rel)
        return {
            "comparison": name,
            "metric": ("NRMSE_pct", "peak_MAE_mN", "delta_NRMSE_pct")[metric_idx],
            "ref_mean": ma,
            "new_mean": mb,
            "ref_over_new_ratio": ma / mb,
            "abs_diff_ref_minus_new": abs_diff,
            "abs_diff_ci95": [float(np.percentile(abs_all, 2.5)), float(np.percentile(abs_all, 97.5))],
            "rel_reduction_pct": rel_red,
            "rel_reduction_ci95": [float(np.percentile(rel_all, 2.5)), float(np.percentile(rel_all, 97.5))],
        }

    # Cache loaded arrays
    cache: dict[tuple, np.ndarray] = {}

    def get_arr(kind: str, protocol: str, case: str, seeds: tuple[int, ...]) -> np.ndarray:
        key = (kind, protocol, case, seeds)
        if key not in cache:
            if kind == "legacy_audio":
                cache[key] = load_legacy_audio_scene_errors(case)
            else:
                cache[key] = load_scene_errors(kind, protocol, case, seeds)
        return cache[key]

    comparisons = {}

    # E1 nominal and shift5
    for cond in ("nominal", "shift5"):
        base = get_arr("base", "joint", cond, (0,))
        high = get_arr("high", "joint", cond, (0,))
        high_p = get_arr("high_prior", "joint", cond, (0,))
        aud = get_arr("audio", "joint", cond, SEEDS_5)
        aud_leg = get_arr("legacy_audio", "fixed", cond, SEEDS_3)
        caus = get_arr("causal", "joint", cond, SEEDS_5)
        multi = get_arr("multimodal", "joint", cond, SEEDS_5)
        hyb = get_arr("hybrid", "joint", cond, SEEDS_5)

        pairs = [
            ("hybrid_vs_mech100", base, hyb),
            ("hybrid_vs_mech1k_prior", high_p, hyb),
            ("hybrid_vs_multimodal", multi, hyb),
            ("hybrid_vs_audio_cosine", aud, hyb),
            ("mech1k_noprior_vs_mech100", base, high),
            ("mech1k_prior_vs_mech1k_noprior", high, high_p),
            ("audio_cosine_vs_mech100", base, aud),
            ("causal_vs_audio_cosine", aud, caus),
            ("audio_cosine_vs_legacy_audio", aud_leg, aud),
            ("multimodal_vs_mech100", base, multi),
        ]
        for label, r_arr, n_arr in pairs:
            for m_idx, m_tag in ((0, "curve"), (1, "peak")):
                k = f"E1.{cond}.{label}.{m_tag}"
                comparisons[k] = contrast(k, r_arr, n_arr, m_idx)

    # E3 unseen waveforms
    for cond in ("single", "hold", "ramp"):
        base = get_arr("base", "joint", cond, (0,))
        hyb = get_arr("hybrid", "joint", cond, SEEDS_5)
        aud = get_arr("audio", "joint", cond, SEEDS_5)
        for label, r_arr, n_arr in (("hybrid_vs_mech100", base, hyb), ("mech100_vs_audio", aud, base)):
            for m_idx, m_tag in ((0, "curve"), (1, "peak")):
                k = f"E3.{cond}.{label}.{m_tag}"
                comparisons[k] = contrast(k, r_arr, n_arr, m_idx)

    # E4 unseen acoustic shifts
    for cond in ("nominal", "shift2p5", "shift5", "shift10", "jitter"):
        aud = get_arr("audio", "nominal", cond, SEEDS_5)
        base = get_arr("base", "nominal", cond, (0,))
        hyb = get_arr("hybrid", "nominal", cond, SEEDS_5)
        for label, r_arr, n_arr in (
            ("audio_vs_mech100", base, aud),
            ("audio_vs_hybrid", hyb, aud),
            ("hybrid_vs_mech100", base, hyb),
        ):
            for m_idx, m_tag in ((0, "curve"), (1, "peak")):
                k = f"E4.{cond}.{label}.{m_tag}"
                comparisons[k] = contrast(k, r_arr, n_arr, m_idx)

    # E5 noise suite
    for cond in ("nominal", "snr40", "snr30", "snr20", "snr10"):
        aud = get_arr("audio", "joint", cond, SEEDS_5)
        base = get_arr("base", "joint", cond, (0,))
        hyb = get_arr("hybrid", "joint", cond, SEEDS_5)
        for label, r_arr, n_arr in (
            ("audio_vs_mech100", base, aud),
            ("hybrid_vs_mech100", base, hyb),
            ("hybrid_vs_audio", aud, hyb),
        ):
            for m_idx, m_tag in ((0, "curve"), (1, "peak")):
                k = f"E5.{cond}.{label}.{m_tag}"
                comparisons[k] = contrast(k, r_arr, n_arr, m_idx)

    # First-3-seed cosine check
    first3_means = []
    for seed in SEEDS_3:
        with np.load(SCORES / f"audio_joint_nominal_{seed}.npz", allow_pickle=False) as z:
            first3_means.append(float(z["errors"][:, 0].mean()))

    # Attribution share of 100 Hz -> 1 kHz (+prior) reduction
    attr = {}
    for cond in ("nominal", "shift5"):
        b = slots[f"formal.mechanics_100Hz.{cond}.NRMSE_pct"]["mean_val"]
        h = slots[f"control.1kHz_without_prior.{cond}"]["mean_val"]
        p = slots["E1.4a" if cond == "nominal" else "E1.4c"]["mean_val"]
        tot = b - p
        rate_part = b - h
        prior_part = h - p
        attr[cond] = {
            "mech100_pct": b,
            "mech1k_noprior_pct": h,
            "mech1k_prior_pct": p,
            "total_drop_pp": tot,
            "rate_drop_pp": rate_part,
            "prior_drop_pp": prior_part,
            "rate_share_of_total_drop_pct": 100.0 * rate_part / tot,
            "prior_share_of_total_drop_pct": 100.0 * prior_part / tot,
        }

    # Hybrid RMSE in mN for E1
    hybrid_mN = {
        "nominal_curve_rmse_mN": slots["E1.6a"]["mean_val"] * SCALE * 10.0,
        "shift5_curve_rmse_mN": slots["E1.6c"]["mean_val"] * SCALE * 10.0,
        "cosine_audio_nominal_curve_rmse_mN": slots["E1.1a"]["mean_val"] * SCALE * 10.0,
        "causal_nominal_curve_rmse_mN": slots["E1.2a"]["mean_val"] * SCALE * 10.0,
        "multimodal_nominal_curve_rmse_mN": slots["E1.5a"]["mean_val"] * SCALE * 10.0,
        "mech1k_noprior_nominal_curve_rmse_mN": slots["control.1kHz_without_prior.nominal"]["mean_val"] * SCALE * 10.0,
        "mech1k_prior_nominal_curve_rmse_mN": slots["E1.4a"]["mean_val"] * SCALE * 10.0,
    }

    stats_out = {
        "scale_N": SCALE,
        "first_3_cosine_seeds_nominal_NRMSE": {
            "seeds": list(SEEDS_3),
            "per_seed": first3_means,
            "mean": statistics.mean(first3_means),
            "sample_sd_ddof1": statistics.stdev(first3_means),
        },
        "sampling_rate_vs_prior_attribution": attr,
        "curve_rmse_mN": hybrid_mN,
        "comparisons": comparisons,
    }
    (PAPER / "final_verified_stats.json").write_text(json.dumps(stats_out, indent=2), encoding="utf-8")
    return stats_out


def make_fig1() -> None:
    """Generate Fig. 1 (3.48 x 4.65 in, 4 stacked panels) from test scenario 0."""
    # Obtain exact h(t) and w(t) via read-only call to cases
    p = cases.parameters("test", "nominal", limit=1)
    _, _, base = cases.dynamics(p, 0, "nominal")
    cands = np.array(cases.scene.CFG["t0_candidates_s"])
    margin = np.stack([base[int(t * 32000):int((t + 0.012) * 32000) + 1].min(0) for t in cands])
    p["t0"] = cands[margin.argmax(0)]
    ex = {k: np.repeat(v, 3) for k, v in p.items()}
    _, h32, w32 = cases.dynamics(ex, cases.BRANCHES, "nominal")
    h2k = h32[::16, 0]
    w2k = w32[::16, 0]

    raw_d0 = FORMAL / "data" / "test" / "nominal" / "00000.npz"
    raw_aud = ROOT / "runs" / "audio_only_from_scratch_20261116" / "predictions" / "blind_audio_seed_2026111603.npz"
    raw_mech = ROOT / "runs" / "contact_mechanics_dual_frequency_4096" / "mechanics" / "blind_free_preload_dual_frequency.npz"
    if raw_d0.exists() and raw_aud.exists() and raw_mech.exists():
        with np.load(raw_d0, allow_pickle=False) as z:
            assert z["group"][0] == 400000 and z["branch"][0] == 0
            w_saved = z["w"][0].astype(np.float64)
            audio_saved = z["audio"][0].astype(np.float64)
        with np.load(raw_aud, allow_pickle=False) as z:
            assert z["group"][0] == 400000 and z["branch"][0] == 0
            w_aud3 = z["wall_force"][0].astype(np.float64)
        with np.load(raw_mech, allow_pickle=False) as z:
            assert z["group"][0] == 400000 and z["branch"][0] == 0 and z["condition"][0] == 1.0
            w_mech = z["wall_force"][0].astype(np.float64)
    else:
        with np.load(PAPER / "fig1_scenario0_traces.npz", allow_pickle=False) as z:
            assert int(z["group"]) == 400000 and int(z["branch"]) == 0
            w_saved = z["w_saved"].astype(np.float64)
            audio_saved = z["audio_saved"].astype(np.float64)
            w_aud3 = z["w_aud3"].astype(np.float64)
            w_mech = z["w_mech"].astype(np.float64)
    assert np.max(np.abs(w2k - w_saved)) < 1e-6
    assert abs(float(w_saved[80:801].max()) - 1.3896978) < 1e-5
    assert abs(float(w_aud3[80:801].max()) - 1.390925) < 1e-5
    assert abs(float(w_mech[80:801].max()) - 1.3963116) < 1e-5

    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "font.size": 8,
        "pdf.fonttype": 42,
        "axes.linewidth": 0.55,
        "mathtext.fontset": "stix",
    })

    fig = plt.figure(figsize=(3.48, 4.68))
    gs = fig.add_gridspec(4, 1, height_ratios=[1.22, 1.0, 0.88, 1.05], hspace=0.40,
                          left=0.16, right=0.97, top=0.97, bottom=0.085)

    # Panel (a): Clean vector schematic of the 1D axial fixture
    ax0 = fig.add_subplot(gs[0])
    ax0.set_xlim(0.0, 10.0)
    ax0.set_ylim(0.0, 3.0)
    ax0.axis("off")
    ax0.text(-0.14, 0.96, "(a)", transform=ax0.transAxes, fontsize=8.0, fontweight="bold", va="top")

    # Pusher body + rod
    ax0.add_patch(FancyBboxPatch((0.15, 0.85), 1.32, 0.85, boxstyle="round,pad=0.02,rounding_size=0.06",
                                 fc="#EDEDED", ec="#444444", lw=0.75))
    ax0.text(0.81, 1.275, "Pusher", ha="center", va="center", fontsize=7.5)
    ax0.add_patch(patches.Rectangle((1.47, 1.13), 0.91, 0.29, fc="#D6D6D6", ec="#444444", lw=0.7))

    # Workpiece
    ax0.add_patch(FancyBboxPatch((2.38, 0.65), 3.12, 1.25, boxstyle="round,pad=0.02,rounding_size=0.06",
                                 fc="#EEF4F8", ec="#204466", lw=0.95))
    ax0.text(3.94, 1.56, r"Workpiece ($m$)", ha="center", va="center", fontsize=7.5, color="#142C42")

    # Force arrows h(t) and w(t)
    ax0.annotate("", xy=(3.18, 1.02), xytext=(2.42, 1.02),
                 arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.25", color="#204466", lw=1.0))
    ax0.text(3.23, 1.02, r"$h(t)$", va="center", ha="left", fontsize=7.5, color="#204466")

    ax0.annotate("", xy=(4.70, 1.02), xytext=(5.46, 1.02),
                 arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.25", color="#B56321", lw=1.0))
    ax0.text(4.65, 1.02, r"$w(t)$", va="center", ha="right", fontsize=7.5, color="#B56321")

    # Displacement arrow x(t), f_x above workpiece
    ax0.annotate("", xy=(4.55, 2.15), xytext=(3.45, 2.15),
                 arrowprops=dict(arrowstyle="-|>,head_width=0.13,head_length=0.22", color="#333333", lw=0.8))
    ax0.text(4.63, 2.15, r"$x(t),\ f_x$", va="center", ha="left", fontsize=7.3, color="#222222")

    # Stop face + Spring (k) + Damper (c) + Rigid wall
    ax0.add_patch(patches.Rectangle((5.50, 0.72), 0.16, 1.11, fc="#D6D6D6", ec="#444444", lw=0.7))
    # Spring on upper track y=1.53
    sx = [5.66, 5.95, 6.08, 6.26, 6.44, 6.62, 6.80, 6.93, 7.22]
    sy = [1.53, 1.53, 1.72, 1.34, 1.72, 1.34, 1.72, 1.53, 1.53]
    ax0.plot(sx, sy, color="#333333", lw=0.8)
    ax0.text(6.44, 1.84, r"$k$", ha="center", va="bottom", fontsize=7.2)
    # Damper on lower track y=0.98
    ax0.plot([5.66, 6.18], [0.98, 0.98], color="#333333", lw=0.8)
    ax0.plot([6.18, 6.18], [0.85, 1.11], color="#333333", lw=0.8)
    ax0.plot([6.12, 6.60], [1.14, 1.14], color="#333333", lw=0.75)
    ax0.plot([6.12, 6.60], [0.82, 0.82], color="#333333", lw=0.75)
    ax0.plot([6.60, 6.60], [0.82, 1.14], color="#333333", lw=0.75)
    ax0.plot([6.60, 7.22], [0.98, 0.98], color="#333333", lw=0.8)
    ax0.text(6.40, 0.72, r"$c$", ha="center", va="top", fontsize=7.2)

    # Rigid wall + hatches
    ax0.plot([7.22, 7.22], [0.62, 1.92], color="#222222", lw=1.1)
    for hy in np.linspace(0.70, 1.86, 6):
        ax0.plot([7.22, 7.42], [hy, hy - 0.14], color="#555555", lw=0.6)
    ax0.text(7.58, 1.275, "Compliant\nstop", ha="left", va="center", fontsize=7.3, color="#222222")

    # Microphone capsule + acoustic waves
    mic_x, mic_y = 6.95, 2.52
    ax0.add_patch(FancyBboxPatch((mic_x - 0.13, mic_y - 0.17), 0.26, 0.34,
                                 boxstyle="round,pad=0.01,rounding_size=0.08",
                                 fc="#E6F2F2", ec="#007777", lw=0.85))
    ax0.plot([mic_x - 0.21, mic_x - 0.21], [mic_y - 0.08, mic_y - 0.18], color="#007777", lw=0.75)
    ax0.plot([mic_x + 0.21, mic_x + 0.21], [mic_y - 0.08, mic_y - 0.18], color="#007777", lw=0.75)
    arc_u = patches.Arc((mic_x, mic_y - 0.10), 0.42, 0.28, theta1=180, theta2=360, color="#007777", lw=0.75)
    ax0.add_patch(arc_u)
    ax0.plot([mic_x, mic_x], [mic_y - 0.24, mic_y - 0.35], color="#007777", lw=0.75)
    # Acoustic arcs arriving from the fixture
    for r in (0.34, 0.48):
        ax0.add_patch(patches.Arc((mic_x - 0.22, mic_y), r, r * 1.15, theta1=135, theta2=225, color="#007777", lw=0.7))
    ax0.text(mic_x + 0.34, mic_y, r"Mixed audio $A(t)$", ha="left", va="center", fontsize=7.3, color="#006060")

    # Shared time axis settings for panels (b), (c), (d)
    t_f = np.arange(801) * 0.5  # 0..400 ms at 2 kHz
    t_a = np.arange(6401) / 16.0  # 0..400 ms at 16 kHz

    # Panel (b): Pusher h(t) and stop reaction w(t)
    ax1 = fig.add_subplot(gs[1])
    ax1.axvspan(0, 40, color="#edf2f0", zorder=0, label="0–40 ms settling")
    ax1.axvline(40, color="#888888", lw=0.6, ls=":")
    ax1.plot(t_f, h2k[:801], color="#204466", ls="--", lw=0.95, label=r"Pusher $h(t)$")
    ax1.plot(t_f, w_saved[:801], color="#1a1a1a", lw=1.15, label=r"Stop $w(t)$")
    ax1.set_xlim(0, 400)
    ax1.set_ylim(0.75, 2.38)
    ax1.set_yticks([1.0, 1.5, 2.0])
    ax1.set_ylabel("Force (N)", fontsize=7.8)
    ax1.set_title(r"(b) Pusher input $h(t)$ and stop reaction $w(t)$", loc="left", fontsize=7.8, pad=2.5)
    ax1.tick_params(labelbottom=False, width=0.5, length=2.5, labelsize=7.3)
    ax1.spines[["right", "top"]].set_visible(False)
    ax1.legend(loc="upper right", fontsize=6.4, frameon=False, ncol=3, handlelength=1.4, columnspacing=0.9)

    # Panel (c): Recorded microphone mixture A(t)
    ax2 = fig.add_subplot(gs[2], sharex=ax1)
    ax2.axvspan(0, 40, color="#edf2f0", zorder=0)
    ax2.axvline(40, color="#888888", lw=0.6, ls=":")
    ax2.axhline(0, color="#aaaaaa", lw=0.45)
    ax2.plot(t_a, audio_saved[:6401] * 1e3, color="#2b5876", lw=0.6)
    ax2.set_ylabel(r"$A(t)$ ($\times 10^{-3}$)", fontsize=7.8)
    ax2.set_ylim(-0.32, 0.34)
    ax2.set_yticks([-0.2, 0.0, 0.2])
    ax2.set_title(r"(c) Zero-sum microphone mixture $A(t)$", loc="left", fontsize=7.8, pad=2.5)
    ax2.tick_params(labelbottom=False, width=0.5, length=2.5, labelsize=7.3)
    ax2.spines[["right", "top"]].set_visible(False)

    # Panel (d): Signed estimation error over 40..400 ms
    ax3 = fig.add_subplot(gs[3], sharex=ax1)
    ax3.axvspan(0, 40, color="#edf2f0", zorder=0)
    ax3.axvline(40, color="#888888", lw=0.6, ls=":")
    ax3.axhline(0, color="#777777", lw=0.55)
    t_win = t_f[80:801]
    err_aud = (w_aud3[80:801] - w_saved[80:801]) * 1000.0
    err_mech = (w_mech[80:801] - w_saved[80:801]) * 1000.0
    ax3.plot(t_win, err_aud, color="#007777", lw=0.85, label="Audio 3 (median seed)")
    ax3.plot(t_win, err_mech, color="#B56321", ls="--", lw=0.95, label="Mechanics (100 Hz)")
    ax3.set_xlim(0, 400)
    ax3.set_xticks([0, 40, 100, 150, 200, 250, 300, 350, 400])
    ax3.set_ylim(-15.5, 21.0)
    ax3.set_yticks([-15, 0, 15])
    ax3.set_xlabel("Time (ms)", fontsize=7.8)
    ax3.set_ylabel("Error (mN)", fontsize=7.8)
    ax3.set_title(r"(d) Signed estimation error ($\hat{w} - w$, 40–400 ms)", loc="left", fontsize=7.8, pad=2.5)
    ax3.tick_params(width=0.5, length=2.5, labelsize=7.3)
    ax3.spines[["right", "top"]].set_visible(False)
    ax3.legend(loc="upper right", fontsize=6.4, frameon=False, ncol=2, handlelength=1.4)

    fig.savefig(PAPER / "fig1_fixture_overview.pdf")
    plt.close(fig)


def make_fig3(slots: dict[str, dict]) -> None:
    """Create 3-panel two-column synthesis figure (7.16 x 2.75 in)."""
    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "font.size": 7.8,
        "pdf.fonttype": 42,
        "axes.linewidth": 0.55,
        "mathtext.fontset": "stix",
    })

    fig, axes = plt.subplots(
        1, 3, figsize=(7.16, 2.86),
        gridspec_kw={"width_ratios": [1.05, 1.28, 1.00], "wspace": 0.36,
                     "left": 0.165, "right": 0.982, "top": 0.835, "bottom": 0.21},
    )

    V = lambda s: slots[s]["mean_val"]
    SD = lambda s: slots[s]["sd_val"] or 0.0

    # --- Panel (a): E1 In-Distribution Error & Attribution (log scale horizontal bars) ---
    ax = axes[0]
    items = [
        ("Causal TCN", V("E1.2a"), SD("E1.2a"), "#4CA6A6"),
        ("Mech. (100 Hz)", V("formal.mechanics_100Hz.nominal.NRMSE_pct"), 0.0, "#B56321"),
        ("Audio (fixed LR)", V("legacy.audio_fixed_lr.nominal.NRMSE_pct"), SD("legacy.audio_fixed_lr.nominal.NRMSE_pct"), "#669E9E"),
        ("Audio (cosine)", V("E1.1a"), SD("E1.1a"), "#007777"),
        ("1 kHz (no prior)", V("control.1kHz_without_prior.nominal"), 0.0, "#D49A3A"),
        ("1 kHz (+ prior)", V("E1.4a"), 0.0, "#E3B868"),
        ("Multimodal TCN", V("E1.5a"), SD("E1.5a"), "#6B5B95"),
        ("Hybrid (100 Hz)", V("E1.6a"), SD("E1.6a"), "#1B4965"),
    ]
    # Plot top-to-bottom in decreasing error
    y_pos = np.arange(len(items))[::-1]
    vals = [x[1] for x in items]
    sds = [x[2] for x in items]
    cols = [x[3] for x in items]
    labels = [x[0] for x in items]

    ax.barh(y_pos, vals, color=cols, height=0.64, edgecolor="none", zorder=2)
    for yp, v, sd in zip(y_pos, vals, sds):
        if sd > 0:
            ax.errorbar(v, yp, xerr=sd, fmt="none", ecolor="#222222", elinewidth=0.7, capsize=1.8, zorder=3)
        x_txt = (v + sd) * 1.10 if sd > 0 else v * 1.10
        ax.text(x_txt, yp, f"{v:.4f}%", va="center", ha="left", fontsize=5.9, color="#222222")

    ax.set_xscale("log")
    ax.set_xlim(0.025, 2.85)
    ax.set_xticks([0.04, 0.1, 0.25, 0.5, 1.0])
    ax.set_xticklabels(["0.04", "0.1", "0.25", "0.5", "1.0"])
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=6.3)
    ax.xaxis.grid(True, which="major", ls=":", lw=0.45, color="#cccccc", zorder=0)
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(axis="x", labelsize=6.6, width=0.5, length=2.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Nominal NRMSE (%, log scale)", fontsize=7.1)
    ax.set_title("(a) E1: In-Distribution (0%)", loc="left", fontsize=7.6, fontweight="bold", pad=6)

    # Place compact annotations strictly in open horizontal bar space (zero overlap with bars/labels)
    ax.text(2.60, 0.0, "11.5× lower\nvs. 100 Hz", va="center", ha="right", fontsize=5.6, color="#1B4965",
            bbox=dict(boxstyle="round,pad=0.18", fc="#EEF4F8", ec="#1B4965", lw=0.45))
    ax.text(2.60, 2.35, "Pos.-only:\n84.21%", va="center", ha="right", fontsize=5.5, color="#555555")

    # --- Panel (b): E3 vs E4 OOD Duality (grouped log-scale bars) ---
    ax = axes[1]
    conds_b = [
        ("Single", "E3.1"),
        ("Trap.\nHold", "E3.2"),
        ("Asym.\nRamp", "E3.3"),
        ("+2.5%\nShift", "E4.1"),
        ("+5%\nShift", "E4.2"),
        ("+10%\nShift", "E4.3"),
        ("±15%\nJitter", "E4.4"),
    ]
    x = np.arange(len(conds_b))
    w_bar = 0.25
    aud_b = [V(p + "a") for _, p in conds_b]
    mech_b = [V(p + "c") for _, p in conds_b]
    hyb_b = [V(p + "e") for _, p in conds_b]

    ax.bar(x - w_bar, aud_b, width=w_bar, color="#007777", label="Audio TCN", zorder=2)
    ax.bar(x, mech_b, width=w_bar, color="#B56321", label="Mechanics (100 Hz)", zorder=2)
    ax.bar(x + w_bar, hyb_b, width=w_bar, color="#1B4965", label="Hybrid", zorder=2)

    ax.axvline(2.5, color="#555555", ls="--", lw=0.75, zorder=3)
    ax.axvspan(-0.5, 2.5, color="#f7f9fb", zorder=0)
    ax.axvspan(2.5, 6.5, color="#faf7f4", zorder=0)

    ax.set_yscale("log")
    ax.set_ylim(0.10, 340.0)
    ax.set_xlim(-0.5, 6.5)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _ in conds_b], fontsize=5.9)
    ax.set_yticks([0.1, 0.5, 2, 10, 50])
    ax.set_yticklabels(["0.1", "0.5", "2", "10", "50"])
    ax.yaxis.grid(True, which="major", ls=":", lw=0.45, color="#cccccc", zorder=1)
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=6.6, width=0.5, length=2.5)
    ax.tick_params(axis="x", width=0.5, length=2.2)
    ax.set_ylabel("Curve NRMSE (%, log scale)", fontsize=7.1)
    ax.set_title("(b) E3 vs. E4: OOD Duality", loc="left", fontsize=7.6, fontweight="bold", pad=6)

    # Top regime subheaders strictly above tallest 56.16% bar
    ax.text(1.0, 285.0, "E3: Waveform\n(Hybrid wins)", ha="center", va="top",
            fontsize=5.7, color="#1B4965", fontweight="bold")
    ax.text(4.5, 285.0, "E4: Acoustic Shifts\n(Audio ~2× lower)", ha="center", va="top",
            fontsize=5.7, color="#007777", fontweight="bold")

    # --- Panel (c): E5 Three-Regime Noise Crossover ---
    ax = axes[2]
    snr_tags = ["Clean", "40", "30", "20", "10"]
    xs = np.arange(len(snr_tags))
    aud_c = [V(f"E5.{i}a") for i in range(5)]
    aud_sd = [SD(f"E5.{i}a") for i in range(5)]
    mech_c = [V(f"E5.{i}c") for i in range(5)]
    hyb_c = [V(f"E5.{i}e") for i in range(5)]
    hyb_sd = [SD(f"E5.{i}e") for i in range(5)]

    # Shaded crossover bands
    ax.axvspan(0.55, 2.45, color="#e9f4f4", alpha=0.75, zorder=0)
    ax.axvspan(2.45, 3.45, color="#e8eef5", alpha=0.80, zorder=0)
    ax.axvspan(3.45, 4.45, color="#f7efe6", alpha=0.85, zorder=0)

    ax.errorbar(xs, aud_c, yerr=aud_sd, fmt="o-", color="#007777", mfc="white", ms=3.5, lw=1.2,
                capsize=2.0, elinewidth=0.7, label="Audio TCN", zorder=3)
    ax.plot(xs, mech_c, "s--", color="#B56321", mfc="white", ms=3.4, lw=1.2,
            label="Mechanics (100 Hz)", zorder=3)
    ax.errorbar(xs, hyb_c, yerr=hyb_sd, fmt="^-", color="#1B4965", mfc="#1B4965", ms=3.8, lw=1.3,
                capsize=2.0, elinewidth=0.7, label="Hybrid", zorder=4)

    ax.set_yscale("log")
    ax.set_ylim(0.025, 34.0)
    ax.set_xlim(-0.35, 4.50)
    ax.set_xticks(xs)
    ax.set_xticklabels(snr_tags, fontsize=6.4)
    ax.set_yticks([0.04, 0.1, 0.5, 1.0, 5.0])
    ax.set_yticklabels(["0.04", "0.1", "0.5", "1", "5"])
    ax.yaxis.grid(True, which="major", ls=":", lw=0.45, color="#cccccc", zorder=1)
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(labelsize=6.6, width=0.5, length=2.5)
    ax.set_xlabel(r"SNR (dB) (+5 $\mu$m encoder)", fontsize=7.0)
    ax.set_ylabel("Curve NRMSE (%, log scale)", fontsize=7.1)
    ax.set_title("(c) E5: Noise Regimes", loc="left", fontsize=7.6, fontweight="bold", pad=6)

    ax.text(1.50, 27.5, "Encoder-\nlimited\n(Audio)", ha="center", va="top", fontsize=5.1, color="#006060")
    ax.text(2.95, 27.5, "20 dB\n(Hybrid)", ha="center", va="top", fontsize=5.1, color="#1B4965", fontweight="bold")
    ax.text(3.98, 27.5, "10 dB\n(Mech.)", ha="center", va="top", fontsize=5.1, color="#8A4612")

    # Shared figure-level legend at top center
    handles, leg_labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.56, 0.985),
               ncol=3, frameon=False, fontsize=7.3, handlelength=1.8, columnspacing=1.6)

    fig.savefig(PAPER / "fig3_regime_analysis.pdf")
    plt.close(fig)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--figs-only", action="store_true")
    args = ap.parse_args()
    slots = load_paper_slots()
    if not args.figs_only:
        stats = compute_verified_stats(slots)
    else:
        stats = json.loads((PAPER / "final_verified_stats.json").read_text(encoding="utf-8"))
    make_fig1()
    make_fig3(slots)
    print(json.dumps({
        "status": "OK",
        "stats_file": str(PAPER / "final_verified_stats.json"),
        "fig1": str(PAPER / "fig1_fixture_overview.pdf"),
        "fig3": str(PAPER / "fig3_regime_analysis.pdf"),
        "key_checks": {
            "E1_nom_hybrid_vs_mech100_ratio": round(stats["comparisons"]["E1.nominal.hybrid_vs_mech100.curve"]["ref_over_new_ratio"], 2),
            "E1_nom_hybrid_vs_mech100_rel_pct": round(stats["comparisons"]["E1.nominal.hybrid_vs_mech100.curve"]["rel_reduction_pct"], 2),
            "E1_nom_rate_share_pct": round(stats["sampling_rate_vs_prior_attribution"]["nominal"]["rate_share_of_total_drop_pct"], 2),
            "E3_hold_hybrid_vs_mech_rel_pct": round(stats["comparisons"]["E3.hold.hybrid_vs_mech100.curve"]["rel_reduction_pct"], 2),
            "E4_shift5_audio_vs_mech_rel_pct": round(stats["comparisons"]["E4.shift5.audio_vs_mech100.curve"]["rel_reduction_pct"], 2),
            "E5_snr20_hybrid_vs_mech_rel_pct": round(stats["comparisons"]["E5.snr20.hybrid_vs_mech100.curve"]["rel_reduction_pct"], 2),
        }
    }, indent=2))


if __name__ == "__main__":
    main()
