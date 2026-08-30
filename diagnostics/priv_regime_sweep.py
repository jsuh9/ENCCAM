"""
priv_regime_sweep.py -- Sensitivity of the maneuver to the public/private
covariance discrepancy.
========================================================================
For a grid of (COV_SCALE, COV_THETA), compares three maneuvers under the
private Pc constraint:

    private-cov AL      the in-house optimum (requires the private covariance)
    public-cov AL       what the public CDM covariance alone yields
    variational + WS    the plaintext twin of the encrypted estimator

Reports, per setting, how many of the public-covariance maneuvers remain
feasible under the private Pc, and the fuel of each method relative to the
private-covariance optimum.

Run:  python diagnostics/priv_regime_sweep.py      (acc2027 env)
"""

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ca_core import build, compute_pc
from cam_core import (solve_mahal_al, assemble_C, precompute_mahal,
                      make_base_per, estimate_var_mahal, PC_MAX, SEED_VAR)

GRID = [(0.83, 25.0), (1.00, 25.0), (1.15, 25.0), (1.15, 0.0), (1.30, 25.0)]


def private_cov(S_z_pub, scale, theta_deg):
    """Scale and rotate the public covariance to synthesize a private one."""
    t = math.radians(theta_deg)
    R = np.array([[math.cos(t), -math.sin(t)],
                  [math.sin(t),  math.cos(t)]])
    return scale * R @ S_z_pub @ R.T


def main():
    _, _, encounter_data, _, N = build(ROOT / "cdm")
    for ed in encounter_data:
        ed["pc_max"] = PC_MAX

    # The public-covariance solve does not depend on the grid; do it once.
    public = {}
    for ed in encounter_data:
        C = assemble_C(ed["C1"], ed["C2"], N)
        res = solve_mahal_al(ed, N, ed["S_z"])
        public[ed["name"]] = (res, ed["mu_z0"] + C @ res["U"], C)

    print(f"{'scale/theta':14s} | {'pub feas':>8s} {'f_pub/f_pr':>10s} |"
          f" {'var feas':>8s} {'f_var/f_pr':>10s} {'ESS':>6s} {'feas%':>6s}")
    print("-" * 74)

    for scale, theta in GRID:
        n_pub = n_var = 0
        r_pub, r_var, ess, feas = [], [], [], []

        for ed in encounter_data:
            S_priv = private_cov(ed["S_z"], scale, theta)
            res_pub, mu_z_pub, C = public[ed["name"]]
            res_priv = solve_mahal_al(ed, N, S_priv)

            if compute_pc(mu_z_pub, S_priv, ed["R"]) <= ed["pc_max"]:
                n_pub += 1
            r_pub.append(res_pub["fuel"] / res_priv["fuel"])

            Q, m_min2 = precompute_mahal(S_priv, ed["R"], ed["pc_max"])
            res_var = estimate_var_mahal(
                ed, N, C, make_base_per(ed, N), 0.5 * res_pub["fuel"],
                SEED_VAR, Q, m_min2, S_z=S_priv, U_center=res_pub["U"])

            if res_var["ok"]:
                n_var += 1
            r_var.append(res_var["fuel"] / res_priv["fuel"])
            ess.append(res_var["ess_K"])
            feas.append(res_var["feas_frac"])

        n = len(encounter_data)
        print(f"{scale:.2f} / {theta:4.0f}deg | {n_pub:6d}/{n} {np.mean(r_pub):10.3f} |"
              f" {n_var:6d}/{n} {np.mean(r_var):10.3f} {np.mean(ess):6.3f}"
              f" {100 * np.mean(feas):5.1f}%")


if __name__ == "__main__":
    main()
