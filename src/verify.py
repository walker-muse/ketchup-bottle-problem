#!/usr/bin/env python3
"""Checker pass: independent recomputation that can fail the build.

Checks: closed-form flow integral against numerical quadrature, the
Newtonian and Bingham limits against their textbook formulas, the
headline numbers recomputed from data/inputs.csv by a second route,
and a scan for personal-information strings in public files.
"""
import csv, json, math, os, sys
from scipy import integrate, stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from model import flow_rate, plug_wall_stress, inp, K_c, n_c, R_c, rho, G

failures = []

def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (" " + detail if detail else ""))
    if not ok:
        failures.append(name)

# 1. Closed form against numerical quadrature of the Rabinowitsch-Mooney
#    integral, at several operating points including near the gate.
for tau_w, ty in [(61.0, 45.0), (61.0, 25.0), (100.0, 45.0), (46.0, 45.0)]:
    numeric, _ = integrate.quad(
        lambda t: t**2 * ((t - ty) / K_c) ** (1 / n_c), ty, tau_w)
    numeric *= math.pi * R_c**3 / tau_w**3
    analytic = flow_rate(R_c, tau_w, ty, K_c, n_c)
    check(f"quadrature tau_w={tau_w} ty={ty}",
          math.isclose(numeric, analytic, rel_tol=1e-6),
          f"numeric={numeric:.6g} analytic={analytic:.6g}")

# 2. Newtonian limit: ty=0, n=1, K=eta must recover Hagen-Poiseuille
#    under the plug-only gravity gradient rho g.
eta = 5.0
tau_w = plug_wall_stress(R_c)
q_hb = flow_rate(R_c, tau_w, 0.0, eta, 1.0)
q_hp = math.pi * R_c**4 * rho * G / (8 * eta)
check("newtonian limit", math.isclose(q_hb, q_hp, rel_tol=1e-9),
      f"hb={q_hb:.6g} hp={q_hp:.6g}")

# 3. Bingham limit: n=1 must recover Buckingham-Reiner.
ty = 45.0
q_b = flow_rate(R_c, tau_w, ty, eta, 1.0)
xi = ty / tau_w
q_br = (math.pi * R_c**4 * rho * G / (8 * eta)
        * (1 - 4 * xi / 3 + xi**4 / 3))
check("bingham limit", math.isclose(q_b, q_br, rel_tol=1e-9),
      f"hb={q_b:.6g} br={q_br:.6g}")

# 4. Gate: no flow at or below yield, flow above it.
check("gate closed", flow_rate(R_c, 45.0, 45.0, K_c, n_c) == 0.0)
check("gate open", flow_rate(R_c, 45.1, 45.0, K_c, n_c) > 0.0)

# 5. Headline recomputed from the inputs table by a second route.
summary = json.load(open(os.path.join(ROOT, "results", "summary.json")))
tau_w2 = inp["density"] * 9.81 * inp["neck_radius"] / 1000 / 2
check("tau_w headline", math.isclose(tau_w2, summary["tau_w_central"],
                                     rel_tol=1e-9))
p2 = 1 - stats.norm.cdf(tau_w2, inp["yield_mean"], inp["yield_sd"])
check("p_stuck headline", math.isclose(p2, summary["p_stuck_central"],
                                       rel_tol=1e-9))
heinz_ms = inp["heinz_speed"] / 1000
check("heinz conversion 0.045 km/h",
      math.isclose(heinz_ms * 3.6, 0.045, rel_tol=1e-9))

# 6. Monte Carlo stuck share against its analytic counterpart at the
#    central bore: sampling bore and density can only move it modestly.
check("mc stuck share sane",
      abs(summary["p_stuck"] - summary["p_stuck_central"]) < 0.06,
      f"mc={summary['p_stuck']:.3f} analytic={summary['p_stuck_central']:.3f}")

# 7. No personal information in public text files.
banned = ["Ma" + "tt", "Cal" + "gary", "Edmon" + "ton", "Alber" + "ta",
          "@pro" + "ton", "@gma" + "il"]
for dirpath, _, files in os.walk(ROOT):
    if "hidden" in dirpath:
        continue
    for fn in files:
        if fn.endswith((".tex", ".md", ".py", ".csv", ".sh")):
            text = open(os.path.join(dirpath, fn), errors="ignore").read()
            for word in banned:
                if word in text:
                    check(f"pii scan {fn}", False, f"found {word!r}")
check("pii scan complete", True)

if failures:
    print("VERIFY FAILED:", failures)
    sys.exit(1)
print("all checks passed")
