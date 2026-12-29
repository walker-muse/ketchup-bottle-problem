#!/usr/bin/env python3
"""Ketchup bottle model: Herschel-Bulkley flow through a bottle neck.

Estimands kept separate throughout:
  (1) the yield gate: will gravity alone start flow in an inverted,
      air-locked glass bottle (plug-only wall stress)?
  (2) the flowing rate once yielded, as mean neck velocity and
      volumetric rate, for the same plug-only driving stress.
  (3) intervention scenarios: tilt angle, tap acceleration, and
      thixotropic breakdown of the yield stress after shaking.
The Heinz pour speed and the Bostwick grade band are checks only and
are never used as model inputs.
"""
import csv, json, math, os
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = 9.81

inp = {}
with open(os.path.join(ROOT, "data", "inputs.csv")) as f:
    for row in csv.DictReader(f):
        inp[row["input"]] = float(row["value"])

rho = inp["density"]
ty_mean, ty_sd = inp["yield_mean"], inp["yield_sd"]
K_c = math.sqrt(inp["consistency_low"] * inp["consistency_high"])  # geometric centre
n_c = 0.5 * (inp["flow_index_low"] + inp["flow_index_high"])
R_c = inp["neck_radius"] / 1000.0
serving_ml = inp["serving"]


def flow_rate(R, tau_w, ty, K, n):
    """Volumetric rate (m3/s) for laminar Herschel-Bulkley tube flow.

    Closed form of Q = (pi R^3 / tau_w^3) * int_{ty}^{tau_w} tau^2 *
    ((tau-ty)/K)^(1/n) dtau.  Zero when tau_w <= ty: the plug fills
    the tube and the material does not flow at all.
    """
    if tau_w <= ty:
        return 0.0
    m = 1.0 / n
    d = tau_w - ty
    integral = K ** (-m) * (
        ty**2 * d ** (m + 1) / (m + 1)
        + 2 * ty * d ** (m + 2) / (m + 2)
        + d ** (m + 3) / (m + 3)
    )
    return math.pi * R**3 / tau_w**3 * integral


def plug_wall_stress(R, rho=rho, g_eff=G):
    """Wall shear stress from the weight of the neck plug alone.

    Force balance on a cylindrical plug: pi R^2 L rho g = 2 pi R L
    tau_w, so tau_w = rho g R / 2, independent of plug length.  This
    is the air-locked case, where the vacuum above the column carries
    the head and only the plug's own weight loads the neck wall.
    """
    return rho * g_eff * R / 2.0


def mean_velocity(R, tau_w, ty, K, n):
    return flow_rate(R, tau_w, ty, K, n) / (math.pi * R**2)


tau_w_c = plug_wall_stress(R_c)
q_c = flow_rate(R_c, tau_w_c, ty_mean, K_c, n_c)
v_c = q_c / (math.pi * R_c**2)
heinz_v = inp["heinz_speed"] / 1000.0
heinz_q_ml = heinz_v * math.pi * R_c**2 * 1e6

# --- Yield gate -------------------------------------------------------------
# Prevalence estimand: share of commercial products (equal weight per
# product, the sampling frame of the 20-product survey) whose static
# yield stress exceeds the plug-only wall stress.  This is a share of
# products on a shelf, not a share of pours; the preference axis is
# handled as a stress case in the paper.
p_stuck_central = 1 - stats.norm.cdf(tau_w_c, ty_mean, ty_sd)
rcrit_mean = 2 * ty_mean / (rho * G) * 1000
rcrit_max = 2 * inp["yield_max"] / (rho * G) * 1000
rcrit_min = 2 * inp["yield_min"] / (rho * G) * 1000
crit_tilt_deg = math.degrees(math.acos(min(1.0, ty_mean / tau_w_c)))
dollop_mm = ty_mean / (rho * G) * 1000

# --- Sensitivity sweeps -----------------------------------------------------
def sweep_rows():
    rows = []
    for Rmm in [9, 10, 11, 12, 13]:
        R = Rmm / 1000
        tw = plug_wall_stress(R)
        v = mean_velocity(R, tw, ty_mean, K_c, n_c)
        rows.append(dict(axis="neck_radius_mm", value=Rmm, tau_w=tw,
                         v_mm_s=v * 1000, q_ml_s=v * math.pi * R**2 * 1e6,
                         p_stuck=1 - stats.norm.cdf(tw, ty_mean, ty_sd)))
    for ty in [25, 35, 45, 55, 65]:
        v = mean_velocity(R_c, tau_w_c, ty, K_c, n_c)
        rows.append(dict(axis="yield_pa", value=ty, tau_w=tau_w_c,
                         v_mm_s=v * 1000, q_ml_s=v * math.pi * R_c**2 * 1e6,
                         p_stuck=float("nan")))
    for label, K, n in [("K_low", inp["consistency_low"], n_c),
                        ("K_high", inp["consistency_high"], n_c),
                        ("n_low", K_c, inp["flow_index_low"]),
                        ("n_high", K_c, inp["flow_index_high"])]:
        v = mean_velocity(R_c, tau_w_c, ty_mean, K, n)
        rows.append(dict(axis=label, value=K if "K" in label else n,
                         tau_w=tau_w_c, v_mm_s=v * 1000,
                         q_ml_s=v * math.pi * R_c**2 * 1e6,
                         p_stuck=float("nan")))
    return rows

sweeps = sweep_rows()
with open(os.path.join(ROOT, "results", "sensitivity.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(sweeps[0].keys())); w.writeheader()
    w.writerows(sweeps)

# --- Monte Carlo joint uncertainty ------------------------------------------
# Independent draws are an assumption: no source reports the joint
# distribution of yield stress, consistency, and bore.  Correlations
# would narrow or widen the tails; the stuck share depends only on
# yield stress against bore and density, so it is the most robust.
rng = np.random.default_rng(20261229)
N = 200_000
ty_s = np.clip(rng.normal(ty_mean, ty_sd, N), 10, 90)
R_s = np.clip(rng.normal(inp["neck_radius"], 1.0, N),
              inp["neck_radius_low"], inp["neck_radius_high"]) / 1000
K_s = np.exp(rng.uniform(math.log(inp["consistency_low"]),
                         math.log(inp["consistency_high"]), N))
n_s = rng.uniform(inp["flow_index_low"], inp["flow_index_high"], N)
rho_s = rng.uniform(inp["density_low"], inp["density_high"], N)
tw_s = rho_s * G * R_s / 2
v_s = np.array([mean_velocity(R_s[i], tw_s[i], ty_s[i], K_s[i], n_s[i])
                for i in range(N)])
flowing = v_s > 0
mc = dict(
    p_stuck=float(np.mean(~flowing)),
    v_median_flowing_mm_s=float(np.median(v_s[flowing]) * 1000),
    v_p10_flowing_mm_s=float(np.percentile(v_s[flowing], 10) * 1000),
    v_p90_flowing_mm_s=float(np.percentile(v_s[flowing], 90) * 1000),
    p_within_factor3_heinz=float(np.mean(
        flowing & (v_s > heinz_v / 3) & (v_s < heinz_v * 3))),
    p_faster_than_heinz=float(np.mean(v_s > heinz_v)),
    serving_median_s=float(np.median(
        serving_ml / (v_s[flowing] * np.pi * R_s[flowing]**2 * 1e6))),
)
np.savez(os.path.join(ROOT, "results", "monte_carlo.npz"),
         v_mm_s=v_s * 1000, ty=ty_s, R_mm=R_s * 1000)

# --- Interventions ----------------------------------------------------------
# Tap: a deceleration a adds rho a R / 2 to the wall stress.
def accel_needed(ty, R=R_c):
    return 2 * ty / (rho * R) - G

tap_a = 30.0  # assumed firm tap: 0.3 m/s stopped in 10 ms
tau_tap = plug_wall_stress(R_c, g_eff=G + tap_a)
# Thixotropic breakdown scenario: shaking halves the effective yield
# stress (labelled assumed factor; sources report collapse and
# recovery over minutes, not a single factor).
v_shaken = mean_velocity(R_c, tau_w_c, ty_mean / 2, K_c, n_c)
q_shaken_ml = v_shaken * math.pi * R_c**2 * 1e6
# Tilt: wall stress scales with the axial gravity component.
tilt = {deg: plug_wall_stress(R_c, g_eff=G * math.cos(math.radians(deg)))
        for deg in [0, 30, 45, 60]}
v_tilt45 = mean_velocity(R_c, tilt[45], ty_mean, K_c, n_c)

# --- Vented head scenario (rejected regime) ---------------------------------
L = inp["neck_length"] / 1000
H = 0.05
tau_vented = R_c / 2 * rho * G * (H + L) / L
v_vented = mean_velocity(R_c, tau_vented, ty_mean, K_c, n_c)
torricelli = math.sqrt(2 * G * (H + L))

# --- Rejected Newtonian score ----------------------------------------------
eta_agitated = 5.0  # Pa s, sourced agitated viscosity about 5000 cP
q_newton_ml = math.pi * R_c**4 * rho * G / (8 * eta_agitated) * 1e6

# --- Temperature stress -----------------------------------------------------
def arrhenius_ratio(Ea, T_cold=278.15, T_warm=296.15):
    return math.exp(Ea / 8.314 * (1 / T_cold - 1 / T_warm))

temp = {}
for label, Ea in [("low", inp["activation_low"]), ("high", inp["activation_high"])]:
    ratio = arrhenius_ratio(Ea)
    v_cold = mean_velocity(R_c, tau_w_c, ty_mean, K_c * ratio, n_c)
    temp[label] = dict(ratio=ratio, v_mm_s=v_cold * 1000)

# --- Bostwick secondary consistency -----------------------------------------
bostwick_v_low = inp["bostwick_low"] * 10 / 30   # mm/s front speed
bostwick_v_high = inp["bostwick_high"] * 10 / 30

summary = dict(
    K_central=K_c, n_central=n_c, tau_w_central=tau_w_c,
    q_central_ml_s=q_c * 1e6, v_central_mm_s=v_c * 1000,
    serving_central_s=serving_ml / (q_c * 1e6),
    heinz_v_mm_s=inp["heinz_speed"], heinz_q_ml_s=heinz_q_ml,
    heinz_serving_s=serving_ml / heinz_q_ml,
    ratio_heinz_to_model=heinz_v / v_c,
    p_stuck_central=p_stuck_central,
    rcrit_mean_mm=rcrit_mean, rcrit_min_mm=rcrit_min, rcrit_max_mm=rcrit_max,
    crit_tilt_deg=crit_tilt_deg, dollop_mm=dollop_mm,
    accel_needed_max_yield=accel_needed(inp["yield_max"]),
    accel_needed_rested80=accel_needed(80.0),
    tau_tap=tau_tap, v_shaken_mm_s=v_shaken * 1000, q_shaken_ml_s=q_shaken_ml,
    serving_shaken_s=serving_ml / q_shaken_ml,
    tilt45_tau=tilt[45], v_tilt45_mm_s=v_tilt45 * 1000,
    tau_vented=tau_vented, v_vented_mm_s=v_vented * 1000,
    torricelli_mm_s=torricelli * 1000,
    q_newton_ml_s=q_newton_ml,
    bostwick_v_low=bostwick_v_low, bostwick_v_high=bostwick_v_high,
    temp_low_ratio=temp["low"]["ratio"], temp_high_ratio=temp["high"]["ratio"],
    temp_low_v=temp["low"]["v_mm_s"], temp_high_v=temp["high"]["v_mm_s"],
    plug_fraction_central=ty_mean / tau_w_c,
    **mc,
)
with open(os.path.join(ROOT, "results", "summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

# Curve data for figures
curve = []
for Rmm in np.linspace(7, 15, 161):
    R = Rmm / 1000
    tw = plug_wall_stress(R)
    curve.append([Rmm, tw] + [mean_velocity(R, tw, ty, K_c, n_c) * 1000
                              for ty in (25, 45, 65)])
with open(os.path.join(ROOT, "results", "radius_curve.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["R_mm", "tau_w", "v_ty25", "v_ty45", "v_ty65"])
    w.writerows(curve)

# Placeholders for the text: every computed number in the prose.
def fmt(x, spec=".2g"):
    if spec == ".2g" and x != 0:
        # Two significant figures without exponent notation, so the
        # prose never carries values like 1.1e+02.
        decimals = max(0, 1 - math.floor(math.log10(abs(x))))
        return f"{x:.{decimals}f}"
    return format(x, spec)

ph = {
    "tau_w": fmt(tau_w_c, ".0f"),
    "tau_ratio": fmt(tau_w_c / ty_mean, ".2f"),
    "v_central": fmt(v_c * 1000, ".2g"),
    "q_central": fmt(q_c * 1e6, ".2g"),
    "serving_central": fmt(serving_ml / (q_c * 1e6), ".0f"),
    "heinz_v": fmt(inp["heinz_speed"], ".3g"),
    "heinz_q": fmt(heinz_q_ml, ".2g"),
    "heinz_serving": fmt(serving_ml / heinz_q_ml, ".1f"),
    "ratio_heinz": fmt(heinz_v / v_c, ".1f"),
    "p_stuck_pct": fmt(p_stuck_central * 100, ".0f"),
    "rcrit_mean": fmt(rcrit_mean, ".1f"),
    "rcrit_min": fmt(rcrit_min, ".1f"),
    "rcrit_max": fmt(rcrit_max, ".0f"),
    "crit_tilt": fmt(crit_tilt_deg, ".0f"),
    "dollop": fmt(dollop_mm, ".1f"),
    "plug_frac_pct": fmt(ty_mean / tau_w_c * 100, ".0f"),
    "k_central": fmt(K_c, ".2g"),
    "n_central": fmt(n_c, ".2g"),
    "mc_p_stuck_pct": fmt(mc["p_stuck"] * 100, ".0f"),
    "mc_v_median": fmt(mc["v_median_flowing_mm_s"], ".2g"),
    "mc_v_p10": fmt(mc["v_p10_flowing_mm_s"], ".2g"),
    "mc_v_p90": fmt(mc["v_p90_flowing_mm_s"], ".2g"),
    "mc_within3_pct": fmt(mc["p_within_factor3_heinz"] * 100, ".0f"),
    "mc_faster_pct": fmt(mc["p_faster_than_heinz"] * 100, ".0f"),
    "mc_serving_median": fmt(mc["serving_median_s"], ".0f"),
    "accel_max": fmt(accel_needed(inp["yield_max"]), ".1f"),
    "accel_rested": fmt(accel_needed(80.0), ".1f"),
    "tau_tap": fmt(tau_tap, ".0f"),
    "v_shaken": fmt(v_shaken * 1000, ".2g"),
    "q_shaken": fmt(q_shaken_ml, ".2g"),
    "serving_shaken": fmt(serving_ml / q_shaken_ml, ".1f"),
    "tilt45_tau": fmt(tilt[45], ".0f"),
    "tau_vented": fmt(tau_vented, ".0f"),
    "v_vented": fmt(v_vented * 1000, ".2g"),
    "torricelli": fmt(torricelli * 1000, ".2g"),
    "q_newton": fmt(q_newton_ml, ".0f"),
    "bostwick_low_v": fmt(bostwick_v_low, ".1f"),
    "bostwick_high_v": fmt(bostwick_v_high, ".1f"),
    "temp_low_ratio": fmt(temp["low"]["ratio"], ".2f"),
    "temp_high_ratio": fmt(temp["high"]["ratio"], ".2f"),
    "temp_low_v": fmt(temp["low"]["v_mm_s"], ".2g"),
    "temp_high_v": fmt(temp["high"]["v_mm_s"], ".2g"),
}
# Sensitivity table rows as placeholders
for row in sweeps:
    key = f"sens_{row['axis']}_{row['value']}".lower().replace(".", "p").replace("-", "_")
    ph[key + "_v"] = fmt(row["v_mm_s"], ".2g")
    if not math.isnan(row["p_stuck"]):
        ph[key + "_pstuck"] = fmt(row["p_stuck"] * 100, ".0f")

with open(os.path.join(ROOT, "results", "placeholders.json"), "w") as f:
    json.dump(ph, f, indent=2)

print(json.dumps(summary, indent=2))
