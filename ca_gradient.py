"""
ca_gradient.py
==============
Augmented Lagrangian collision-avoidance solver (gradient reference).
Requires ca_core.py in the same directory. aug_lagrangian is importable;
the experiment runs on direct execution.
"""

import math
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from ca_core import (build, compute_pc, grad_pc,
                     assemble_C, unpack_U, mu_z_of_U,
                     make_weights, fuel_cost_and_grad,
                     run_verification,
                     PC_MAX, DV_MAX, MU_P)

CDM_DIR = Path("cdm")
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Augmented Lagrangian optimizer
# ============================================================
def aug_lagrangian(mu_z0, S_z, C1, C2, R, N, lev1, lev2,
                   pc_max=PC_MAX, gamma=0.0,
                   rho_init=10.0, rho_growth=2.0,
                   outer_iter=40, inner_iter=100,
                   tol=1e-10, c_arm=1e-4, beta=0.5):
    """
    Minimize total delta-v s.t. Pc <= pc_max and ||dv_k|| <= DV_MAX.
    Augmented Lagrangian with Armijo backtracking gradient descent.
    Returns (U_opt, pc_history).
    """
    C   = assemble_C(C1, C2, N)
    w   = make_weights(lev1, lev2, N, gamma)
    U   = np.zeros(6*N)
    lam = 0.0; rho = rho_init
    pc_hist = []

    for _ in range(outer_iter):
        for _ in range(inner_iter):
            fuel, g_fuel = fuel_cost_and_grad(U, w, N)
            mu_z  = mu_z_of_U(U, mu_z0, C)
            pc    = compute_pc(mu_z, S_z, R)
            h     = pc - pc_max
            dv1, dv2 = unpack_U(U, N)
            dvs   = np.vstack([dv1, dv2]); norms = np.linalg.norm(dvs, axis=1)
            dv_v  = np.maximum(norms - DV_MAX, 0.0)
            J     = fuel + lam*h + 0.5*rho*h**2 + MU_P*np.dot(dv_v, dv_v)
            g     = g_fuel + (lam + rho*h) * (C.T @ grad_pc(mu_z, S_z, R))
            for i in range(2*N):
                if dv_v[i] > 0 and norms[i] > 1e-12:
                    g[3*i:3*(i+1)] += 2*MU_P*dv_v[i]*dvs[i]/norms[i]
            g_norm = np.linalg.norm(g)
            if g_norm < tol:
                break
            alpha = 1.0
            for _ in range(80):
                U_new  = U - alpha*g
                mu_z_n = mu_z_of_U(U_new, mu_z0, C)
                pc_n   = compute_pc(mu_z_n, S_z, R)
                h_n    = pc_n - pc_max
                dv1n, dv2n = unpack_U(U_new, N)
                dv_vn  = np.maximum(
                    np.linalg.norm(np.vstack([dv1n, dv2n]), axis=1) - DV_MAX, 0.)
                J_new  = (fuel_cost_and_grad(U_new, w, N, grad=False)
                          + lam*h_n + 0.5*rho*h_n**2 + MU_P*np.dot(dv_vn, dv_vn))
                if J_new < J - c_arm*alpha*g_norm**2:
                    break
                alpha *= beta
            U = U - alpha*g

        pc  = compute_pc(mu_z_of_U(U, mu_z0, C), S_z, R)
        lam = max(lam + rho*(pc - pc_max), 0.0)
        rho *= rho_growth
        pc_hist.append(pc)
        if pc <= pc_max:
            break

    return U, pc_hist


# ============================================================
# Experiment driver (runs only on direct execution)
# ============================================================
def _run_experiment():
    PC_MAX_OPT = 1e-4
    GAMMA_OPT  = 0.0

    cdms, prop_results, encounter_data, t_man_s, N_MAN = build(CDM_DIR)

    results = []
    print(f"\n{'CDM':46s}  {'Pc_CDM':>9s}  {'Pc0':>9s}  {'Pc_final':>9s}  "
          f"{'dv[mm/s]':>10s}  {'iters':>5s}")
    print("-" * 95)

    for ed, entry in zip(encounter_data, prop_results):
        C   = assemble_C(ed["C1"], ed["C2"], N_MAN)
        pc0 = compute_pc(ed["mu_z0"], ed["S_z"], ed["R"])
        U, ph = aug_lagrangian(ed["mu_z0"], ed["S_z"], ed["C1"], ed["C2"],
                               ed["R"], N_MAN, ed["lev1"], ed["lev2"],
                               pc_max=PC_MAX_OPT, gamma=GAMMA_OPT)
        pc_f = compute_pc(mu_z_of_U(U, ed["mu_z0"], C), ed["S_z"], ed["R"])
        dv1, dv2 = unpack_U(U, N_MAN)
        tv   = (np.linalg.norm(dv1,axis=1).sum() +
                np.linalg.norm(dv2,axis=1).sum()) * 1e3
        name = ed["name"].replace("2026-05-14--","").replace(".cdm","")[:44]
        print(f"  {name:44s}  {entry['header']['pc']:9.2e}  {pc0:9.2e}  "
              f"{pc_f:9.2e}  {tv:10.4f}  {len(ph):5d}")
        results.append({"name": ed["name"], "header": entry["header"],
                        "ed": ed, "U": U, "pc0": pc0, "pc_final": pc_f, "C": C})

    # Verification (all 3 checks)
    run_verification(results, cdms, encounter_data, t_man_s, N_MAN,
                     pc_max=PC_MAX_OPT, dv_max=DV_MAX)

    # --- Plots: summary bar chart ---
    names  = [r["name"].replace("2026-05-14--","").replace(".cdm","") for r in results]
    x = np.arange(len(names)); bw = 0.25
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.bar(x-bw, [r["pc0"]          for r in results], bw, label="Pc_0",     color="steelblue")
    ax.bar(x,    [r["header"]["pc"] for r in results], bw, label="Pc_CDM",   color="gray")
    ax.bar(x+bw, [r["pc_final"]     for r in results], bw, label="Pc_final", color="darkorange")
    ax.axhline(PC_MAX_OPT, color="red", ls="--", lw=1.5, label=f"Pc_max={PC_MAX_OPT:.0e}")
    ax.set_yscale("log"); ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Pc"); ax.legend(fontsize=9); ax.grid(True, axis="y", alpha=0.3)
    ax.set_title(f"Augmented Lagrangian  Pc_max={PC_MAX_OPT:.0e}")
    plt.tight_layout()
    plt.savefig(str(FIG_DIR / "ca_gradient_summary.png"), dpi=150)

    plt.show()

    # --- Plots: delta-v profiles ---
    N_COLS = 3; n_rows = math.ceil(len(results) / N_COLS)
    fig, axes = plt.subplots(n_rows, N_COLS, figsize=(6*N_COLS, 4*n_rows))
    axes = np.array(axes).reshape(n_rows, N_COLS)
    for idx, res in enumerate(results):
        ax = axes[idx//N_COLS, idx%N_COLS]
        dv1, dv2 = unpack_U(res["U"], N_MAN)
        ax.stem(t_man_s/60, np.linalg.norm(dv1, axis=1)*1e3,
                linefmt="b-",  markerfmt="bD", basefmt=" ", label="obj1")
        ax.stem(t_man_s/60, np.linalg.norm(dv2, axis=1)*1e3,
                linefmt="r--", markerfmt="rs", basefmt=" ", label="obj2")
        ax.set_title(res["name"].replace("2026-05-14--","").replace(".cdm",""), fontsize=8)
        ax.set_xlabel("t before TCA [min]"); ax.set_ylabel("||dv|| [mm/s]")
        ax.legend(fontsize=7); ax.grid(True, alpha=0.3)
    for idx in range(len(results), n_rows*N_COLS):
        axes[idx//N_COLS, idx%N_COLS].set_visible(False)
    plt.tight_layout()
    plt.savefig(str(FIG_DIR / "ca_gradient_dv_profiles.png"), dpi=150)
    plt.show()


if __name__ == "__main__":
    _run_experiment()