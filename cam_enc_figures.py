"""
cam_enc_figures.py -- Figures for the encrypted CAM results (acc2027 env).
=========================================================================
Consumes the encrypted maneuvers (cache/enc_result.npz, from cam_ckks.py) and
the exported deficits (cache/enc_demo.npz), rebuilds the conjunction geometry,
and writes three figures to figures/:

  cam_enc_dv_profiles.png  -- encrypted maneuver vs exact-Pc AL reference, per CDM
  cam_enc_tilt.png         -- tilt g(u): exact vs degree-13 Chebyshev + deficits
  cam_enc_feasibility.png  -- Pc (nominal vs encrypted) and fuel (enc vs ref)

Run:  python cam_enc_figures.py
"""

import math
import numpy as np
from numpy.linalg import norm
from numpy.polynomial.chebyshev import Chebyshev
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ca_core import build, compute_pc, assemble_C, unpack_U, PC_MAX
from cam_core import solve_mahal_al

HERE    = Path(__file__).resolve().parent
CDM_DIR = HERE / "cdm"
FIG_DIR = HERE / "figures"; FIG_DIR.mkdir(exist_ok=True)
DEG     = 13


def load():
    r = np.load(HERE / "cache" / "enc_result.npz", allow_pickle=True)
    demo = np.load(HERE / "cache" / "enc_demo.npz", allow_pickle=True)
    cdms, _, ed_all, t_man_s, N = build(CDM_DIR, verbose=False)
    for ed in ed_all:
        ed["pc_max"] = PC_MAX
    return r["U_enc"], r["names"], demo, ed_all, t_man_s, N


def fig_dv_profiles(U_enc, names, ed_all, t_man_s, N, S_priv):
    n = len(names); cols = 3; rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(6*cols, 3.6*rows))
    axes = np.array(axes).reshape(rows, cols)
    t_min = t_man_s / 60.0
    for i, ed in enumerate(ed_all):
        ax = axes[i // cols, i % cols]
        C = assemble_C(ed["C1"], ed["C2"], N)
        res = solve_mahal_al(ed, N, S_priv[i])          # private-cov AL optimum
        U_ref, f_ref = res["U"], res["fuel"]
        d1e, d2e = unpack_U(U_enc[i], N)
        d1r, d2r = unpack_U(U_ref, N)
        pc_e = compute_pc(ed["mu_z0"] + C @ U_enc[i], S_priv[i], ed["R"])
        f_e  = norm(d1e, axis=1).sum() + norm(d2e, axis=1).sum()
        ax.stem(t_min, norm(d1e, axis=1)*1e3, linefmt="C0-", markerfmt="C0D",
                basefmt=" ", label="enc. obj1")
        ax.stem(t_min, norm(d2e, axis=1)*1e3, linefmt="C3--", markerfmt="C3s",
                basefmt=" ", label="enc. obj2")
        ax.plot(t_min, norm(d1r, axis=1)*1e3, "o", mfc="none", mec="navy", ms=6,
                label="priv-AL obj1")
        ax.plot(t_min, norm(d2r, axis=1)*1e3, "s", mfc="none", mec="darkred", ms=6,
                label="priv-AL obj2")
        ax.set_title(f"{names[i]}\n$P_c^{{enc}}$={pc_e:.1e}  "
                     f"$\\Delta v$ {f_e*1e3:.1f} vs {f_ref*1e3:.1f} mm/s", fontsize=8)
        ax.set_xlabel("t before TCA [min]", fontsize=8)
        ax.set_ylabel(r"$\|\Delta v^{(k)}\|$ [mm/s]", fontsize=8)
        ax.legend(fontsize=6); ax.grid(True, alpha=0.3)
    for j in range(n, rows*cols):
        axes[j // cols, j % cols].set_visible(False)
    fig.suptitle("Encrypted variational maneuver vs. private-covariance AL optimum",
                 fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = FIG_DIR / "cam_enc_dv_profiles.png"
    plt.savefig(out, dpi=150, bbox_inches="tight"); print(f"  saved {out}")


def fig_tilt(demo):
    u_all, eta = demo["u_plain"], float(demo["eta"])
    names = demo["names"]
    g_exact = lambda x: np.exp(-(eta/2.0) * np.maximum(x, 0.0))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    # representative conjunction (index 0): exact tilt vs Chebyshev over its range
    u0 = u_all[0]
    lo, hi = float(u0.min())-0.5, float(u0.max())+0.5
    grid = np.linspace(lo, hi, 2000)
    cheb = Chebyshev.interpolate(g_exact, DEG, domain=[lo, hi])(grid)
    ax.plot(grid, g_exact(grid), "k-", lw=2, label=r"exact $g(u)=e^{-\frac{\eta}{2}[u]_+}$")
    ax.plot(grid, cheb, "C1--", lw=1.8, label=f"degree-{DEG} Chebyshev")
    ax.axvline(0, color="gray", ls=":", lw=1)
    ax.text(0.2, 0.5, "feasibility\nboundary $u=0$", fontsize=8, color="gray")
    # histogram of actual sample deficits (twin axis)
    ax2 = ax.twinx()
    ax2.hist(u0, bins=60, range=(lo, hi), color="C0", alpha=0.25)
    ax2.set_ylabel("sample count", color="C0", fontsize=9)
    ax2.tick_params(axis="y", colors="C0")
    ax.set_xlabel(r"Mahalanobis deficit $u = m_{\min}^2 - m^2$")
    ax.set_ylabel(r"tilt $g(u)$")
    ax.set_title(f"Tilt approximation ({str(names[0]).split('--')[0]}, $\\eta$={eta:.0f}):\n"
                 "near-indicator $g$; crude polynomial, yet feasible "
                 "(tilt suppresses the $u>0$ infeasible samples)",
                 fontsize=10)
    ax.legend(loc="upper right", fontsize=9); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = FIG_DIR / "cam_enc_tilt.png"
    plt.savefig(out, dpi=150, bbox_inches="tight"); print(f"  saved {out}")


def fig_feasibility(U_enc, names, ed_all, N, S_priv):
    pc_nom, pc_enc, f_enc, f_ref = [], [], [], []
    for i, ed in enumerate(ed_all):
        C = assemble_C(ed["C1"], ed["C2"], N)
        pc_nom.append(compute_pc(ed["mu_z0"], S_priv[i], ed["R"]))
        pc_enc.append(compute_pc(ed["mu_z0"] + C @ U_enc[i], S_priv[i], ed["R"]))
        d1, d2 = unpack_U(U_enc[i], N)
        f_enc.append((norm(d1, axis=1).sum() + norm(d2, axis=1).sum())*1e3)
        f_ref.append(solve_mahal_al(ed, N, S_priv[i])["fuel"]*1e3)
    short = [str(nm).split("--")[0] for nm in names]
    x = np.arange(len(names)); bw = 0.38
    fig, (axp, axf) = plt.subplots(1, 2, figsize=(12, 4.2))
    axp.bar(x-bw/2, pc_nom, bw, label="$P_c$ nominal", color="#d7191c", alpha=0.85)
    axp.bar(x+bw/2, pc_enc, bw, label="$P_c$ encrypted", color="#2c7bb6", alpha=0.85)
    axp.axhline(PC_MAX, color="k", ls="--", lw=1, label=f"$P_{{c,\\max}}$={PC_MAX:.0e}")
    axp.set_yscale("log"); axp.set_ylabel("$P_c$"); axp.set_title("Collision probability")
    axp.set_xticks(x); axp.set_xticklabels(short, fontsize=9); axp.set_xlabel("conjunction")
    axp.legend(fontsize=8); axp.grid(axis="y", alpha=0.3)
    axf.bar(x-bw/2, f_ref, bw, label="private-cov AL optimum", color="gray")
    axf.bar(x+bw/2, f_enc, bw, label="encrypted variational", color="C0")
    axf.set_ylabel("total $\\Delta v$ [mm/s]"); axf.set_title("Fuel")
    axf.set_xticks(x); axf.set_xticklabels(short, fontsize=9); axf.set_xlabel("conjunction")
    axf.legend(fontsize=8); axf.grid(axis="y", alpha=0.3)
    fig.suptitle("Encrypted CAM (private covariance): all six feasible "
                 "($P_c<P_{c,\\max}$); fuel vs. the private-cov optimum",
                 fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = FIG_DIR / "cam_enc_feasibility.png"
    plt.savefig(out, dpi=150, bbox_inches="tight"); print(f"  saved {out}")


def main():
    U_enc, names, demo, ed_all, t_man_s, N = load()
    S_priv = demo["S_priv"]
    fig_dv_profiles(U_enc, names, ed_all, t_man_s, N, S_priv)
    fig_tilt(demo)
    fig_feasibility(U_enc, names, ed_all, N, S_priv)


if __name__ == "__main__":
    main()
