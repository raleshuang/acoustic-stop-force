"""Generate IEEE Sensors Journal Graphical Abstract (672x456 px, <45 kB)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "stix"})
fig = plt.figure(figsize=(6.72, 4.56), dpi=100)
fig.patch.set_facecolor("white")

# Top schematic + architecture banner
ax0 = fig.add_axes([0.025, 0.55, 0.95, 0.42])
ax0.set_xlim(0, 10); ax0.set_ylim(0, 3.35); ax0.axis("off")
ax0.text(0.05, 3.25, "Single-Microphone + 100 Hz Encoder Virtual Stop-Force Sensing",
         fontsize=10.2, fontweight="bold", color="#142C42", va="top")
ax0.add_patch(FancyBboxPatch((0.08, 0.62), 1.08, 0.95, boxstyle="round,pad=0.03", fc="#EDEDED", ec="#444444", lw=1.0))
ax0.text(0.62, 1.10, "Pusher\n$h(t)$", ha="center", va="center", fontsize=8.0)
ax0.add_patch(FancyBboxPatch((1.44, 0.48), 1.92, 1.24, boxstyle="round,pad=0.03", fc="#EEF4F8", ec="#204466", lw=1.2))
ax0.text(2.40, 1.26, "Workpiece ($m$)", ha="center", va="center", fontsize=8.1, fontweight="bold", color="#142C42")
ax0.text(2.40, 0.78, "$x(t)$ @ 100 Hz", ha="center", va="center", fontsize=7.5, color="#333333")
ax0.add_patch(FancyBboxPatch((3.64, 0.58), 1.44, 1.04, boxstyle="round,pad=0.03", fc="#FDF3EB", ec="#B56321", lw=1.2))
ax0.text(4.36, 1.10, "Compliant Stop\n$w(t),\\ (k,c)$", ha="center", va="center", fontsize=7.6, color="#8A4612")
ax0.annotate("", xy=(1.42, 1.10), xytext=(1.17, 1.10), arrowprops=dict(arrowstyle="-|>", color="#204466", lw=1.3))
ax0.annotate("", xy=(3.38, 1.10), xytext=(3.63, 1.10), arrowprops=dict(arrowstyle="-|>", color="#B56321", lw=1.3))
ax0.add_patch(FancyBboxPatch((1.65, 2.02), 2.95, 0.58, boxstyle="round,pad=0.03", fc="#E6F4F4", ec="#007777", lw=1.1))
ax0.text(3.125, 2.31, "1 Passive Mic: Zero-Sum $A(t)$", ha="center", va="center", fontsize=7.7, color="#005A5A", fontweight="bold")
ax0.add_patch(FancyBboxPatch((5.46, 0.48), 4.44, 2.14, boxstyle="round,pad=0.04", fc="#F4F7FA", ec="#1B4965", lw=1.3))
ax0.text(7.68, 2.30, "Hybrid Residual Estimator", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#1B4965")
ax0.text(7.68, 1.64, r"$\hat{w}_{\mathrm{hyb}} = \hat{w}_{\mathrm{mech}}(A,x_{100}) + \Delta\hat{w}_{\mathrm{TCN}}(A, A-\hat{A}_{\mathrm{mech}})$",
         ha="center", va="center", fontsize=7.8, color="#142C42")
ax0.text(7.68, 0.92, "71.7k-param ResTCN removes 100 Hz aliasing\n0.0395% NRMSE (0.29 mN) | 11.5x vs. Mech.",
         ha="center", va="center", fontsize=7.1, color="#222222")
ax0.annotate("", xy=(5.42, 1.35), xytext=(5.10, 1.35), arrowprops=dict(arrowstyle="-|>", color="#1B4965", lw=1.4))

# Bottom-left: E1 In-Distribution Error (log bars)
ax1 = fig.add_axes([0.15, 0.11, 0.33, 0.36])
names = ["Hybrid (100 Hz)", "Multimodal TCN", "1 kHz + Prior", "Audio TCN", "Mech. (100 Hz)"]
vals = [0.0395, 0.1601, 0.2163, 0.2773, 0.4551]
cols = ["#1B4965", "#6B5B95", "#E3B868", "#007777", "#B56321"]
y = np.arange(len(names))
ax1.barh(y, vals, color=cols, height=0.62)
for yi, v in zip(y, vals):
    ax1.text(v * 1.10, yi, f"{v:.4f}%" if yi == 0 else f"{v:.3f}%", va="center", fontsize=7.4, fontweight="bold" if yi == 0 else "normal")
ax1.set_xscale("log"); ax1.set_xlim(0.025, 1.45); ax1.set_yticks(y); ax1.set_yticklabels(names, fontsize=7.8)
ax1.set_xlabel("Nominal Curve NRMSE (%)", fontsize=8.0); ax1.set_title("(a) Calibrated Accuracy (11.5x Gain)", fontsize=8.5, fontweight="bold", loc="left")
ax1.spines[["right", "top"]].set_visible(False); ax1.tick_params(labelsize=7.5)

# Bottom-right: E5 Noise Crossover + OOD Regimes
ax2 = fig.add_axes([0.58, 0.11, 0.38, 0.37])
xs = np.arange(5); snr = ["Clean", "40 dB", "30 dB", "20 dB", "10 dB"]
ax2.plot(xs, [0.2773, 0.3059, 0.4811, 1.3066, 3.9144], "o-", color="#007777", lw=1.6, ms=4.5, label="Audio TCN")
ax2.plot(xs, [0.4551, 0.7215, 0.7387, 0.8691, 1.5672], "s--", color="#B56321", lw=1.6, ms=4.5, label="Mechanics")
ax2.plot(xs, [0.0395, 0.5473, 0.5948, 0.8191, 1.7011], "^-", color="#1B4965", lw=1.8, ms=5.0, label="Hybrid")
ax2.set_yscale("log"); ax2.set_ylim(0.03, 7.5); ax2.set_xticks(xs); ax2.set_xticklabels(snr, fontsize=7.5)
ax2.set_ylabel("NRMSE (%)", fontsize=8.0); ax2.set_xlabel("Acoustic SNR (+5 um encoder)", fontsize=8.0)
ax2.set_title("(b) Three-Regime SNR Crossover", fontsize=8.5, fontweight="bold", loc="left")
ax2.spines[["right", "top"]].set_visible(False); ax2.tick_params(labelsize=7.5)
ax2.legend(loc="lower right", frameon=False, fontsize=7.2)

fig.savefig(OUT / "gagraphic.pdf")
fig.savefig(OUT / "gagraphic.png", dpi=100)
plt.close(fig)
im = Image.open(OUT / "gagraphic.png").convert("RGB")
assert im.size == (672, 456), im.size
for q in (82, 76, 70, 64, 58):
    im.save(OUT / "gagraphic.jpg", "JPEG", quality=q, optimize=True)
    if (OUT / "gagraphic.jpg").stat().st_size <= 44000:
        break
cap = "A compact mechanics-plus-residual TCN recovers compliant-stop force from one passive microphone and 100 Hz kinematics (0.0395% NRMSE, 11.5x error reduction), characterizing observability, OOD duality, and noise crossover regimes."
assert len(cap.split()) <= 30, len(cap.split())
(OUT / "graphical_abstract_caption.txt").write_text(cap + "\n", encoding="utf-8")
print("JPG size (bytes):", (OUT / "gagraphic.jpg").stat().st_size, "| Caption words:", len(cap.split()))
