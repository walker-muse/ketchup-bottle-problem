#!/usr/bin/env python3
"""Figures drawn from results files only."""
import csv, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
summary = json.load(open(os.path.join(ROOT, "results", "summary.json")))
plt.rcParams.update({"font.size": 9, "figure.dpi": 200})

# Fig 1: mean neck velocity against bore radius, three yield stresses
rows = list(csv.DictReader(open(os.path.join(ROOT, "results", "radius_curve.csv"))))
R = [float(r["R_mm"]) for r in rows]
fig, ax = plt.subplots(figsize=(3.4, 2.6))
for key, label in [("v_ty25", r"$\tau_y=25$ Pa"), ("v_ty45", r"$\tau_y=45$ Pa"),
                   ("v_ty65", r"$\tau_y=65$ Pa")]:
    v = [max(float(r[key]), 1e-4) for r in rows]
    ax.semilogy(R, v, label=label)
ax.axhline(summary["heinz_v_mm_s"], color="k", ls="--", lw=1,
           label="claimed pour speed")
ax.axvline(11, color="gray", ls=":", lw=1)
ax.set_xlabel("neck bore radius (mm)")
ax.set_ylabel("mean neck velocity (mm/s)")
ax.set_ylim(1e-3, 1e4)
ax.legend(fontsize=7, loc="lower right")
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_radius.pdf")); plt.close(fig)

# Fig 2: Monte Carlo distribution of flowing velocities
data = np.load(os.path.join(ROOT, "results", "monte_carlo.npz"))
v = data["v_mm_s"]; flowing = v[v > 0]
fig, ax = plt.subplots(figsize=(3.4, 2.6))
ax.hist(np.log10(np.maximum(flowing, 1e-4)), bins=60, color="#b03a2e", alpha=0.85)
ax.axvline(np.log10(summary["heinz_v_mm_s"]), color="k", ls="--", lw=1,
           label="claimed pour speed")
ax.axvline(np.log10(summary["v_central_mm_s"]), color="navy", ls=":", lw=1.2,
           label="central inputs")
ax.set_xlabel(r"$\log_{10}$ mean neck velocity (mm/s), flowing draws only")
ax.set_ylabel("draws")
ax.legend(fontsize=7)
ax.grid(True, alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_mc.pdf")); plt.close(fig)

# Fig 3: wall stress against tilt, with the measured yield band
deg = np.linspace(0, 80, 200)
tau = summary["tau_w_central"] * np.cos(np.radians(deg))
fig, ax = plt.subplots(figsize=(3.4, 2.6))
ax.axhspan(25, 65, color="#b03a2e", alpha=0.15,
           label="measured yield range, 20 products")
ax.axhline(45, color="#b03a2e", lw=1, label="measured yield mean")
ax.plot(deg, tau, color="navy", label="plug wall stress, 11 mm bore")
ax.axvline(summary["crit_tilt_deg"], color="gray", ls=":", lw=1)
ax.set_xlabel("bottle axis from vertical (degrees)")
ax.set_ylabel("stress (Pa)")
ax.legend(fontsize=7, loc="lower left")
ax.grid(True, alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_tilt.pdf")); plt.close(fig)

# Fig 4: sensitivity of velocity to one input at a time
sens = list(csv.DictReader(open(os.path.join(ROOT, "results", "sensitivity.csv"))))
labels, vals = [], []
for r in sens:
    if r["axis"] in ("neck_radius_mm", "yield_pa"):
        labels.append(f"{r['axis'].replace('_mm','').replace('_pa','')}={r['value']}")
        vals.append(max(float(r["v_mm_s"]), 1e-4))
fig, ax = plt.subplots(figsize=(3.4, 2.8))
ax.barh(labels[::-1], np.log10(vals[::-1]), color="#2e6da4")
ax.axvline(np.log10(summary["heinz_v_mm_s"]), color="k", ls="--", lw=1)
ax.axvline(np.log10(summary["v_central_mm_s"]), color="navy", ls=":", lw=1.2)
ax.set_xlabel(r"$\log_{10}$ mean neck velocity (mm/s)")
ax.grid(True, axis="x", alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_sensitivity.pdf")); plt.close(fig)
print("figures drawn")
