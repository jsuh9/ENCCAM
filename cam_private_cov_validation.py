"""
cam_private_cov_validation.py
=============================
Validates the privacy-preserving CAM workflow:

  Phase 1 (public):  solve Mahalanobis AL using CDM-disclosed covariance
                     Sigma_z_pub  ->  U_warm  (no private data used)
  Phase 2 (private): run variational estimator using each operator's refined
                     private covariance Sigma_z_priv, seeded from U_warm

Artificial private covariances are generated from the public CDM covariance
by applying a rotation (COV_THETA degrees) and a scale change (COV_SCALE).
This models operators holding covariance estimates that differ from the CDM
in shape and size -- realistic because operators may use independent sensors
or orbit-determination methods not reflected in the CDM.

Four methods compared (feasibility always judged by PRIVATE Pc):
  AL (priv Sigma_z)     -- gold standard: full Mahalanobis AL with private cov.
  AL (pub Sigma_z)      -- warm-start source: full Mahalanobis AL with public cov.
                           Also checked against private Pc to expose any gap.
  Var priv + pub WS     -- variational (private Sigma_z), warm-started from
                           the public AL solution.  The proposed workflow.
  Var priv cold         -- variational (private Sigma_z), cold start (U=0).
                           Baseline showing what warm start buys.

Shared solver/estimator machinery lives in cam_core.py.

Run from the repository root:
    python cam_private_cov_validation.py
Writes:
    figures/cam_priv_cov_dv_profiles.png
    figures/cam_priv_cov_fuel.png
"""

import math
import numpy as np
from numpy.linalg import norm
from pathlib import Path

from ca_core import build, compute_pc, assemble_C, unpack_U, PC_MAX
from cam_core import (
    precompute_mahal, solve_mahal_al, estimate_var_mahal, make_base_per,
    K_VAR, SIG_VAR, ETA_VAR, SEED_VAR,
)

PROJECT_ROOT = Path(__file__).resolve().parent
CDM_DIR      = PROJECT_ROOT / "cdm"
FIG_DIR      = PROJECT_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---- Private covariance generation parameters ----
# The private covariance is synthesized from the public CDM covariance by scaling
# and rotating the uncertainty ellipse. COV_SCALE < 1 gives a tighter private
# estimate than the public one, COV_SCALE > 1 a wider one; COV_THETA models a
# differing principal-axis orientation.
COV_SCALE = 0.83   # scale of the private covariance relative to the public one
COV_THETA = 25.0   # rotation of the uncertainty ellipse, degrees

# ---- Variational temperature (this driver scales to the PUBLIC AL fuel) ----
LAM_REL_VAR = 0.5


# ============================================================
# Section 1: Private covariance generation
# ============================================================

def make_private_cov(S_z_pub):
    """
    Generate a synthetic private joint encounter-plane covariance from the
    CDM-disclosed public one by applying COV_SCALE and COV_THETA.

    Models operators holding a covariance that differs from the CDM in both
    magnitude (COV_SCALE) and orientation (COV_THETA).  The private covariance
    is NOT a simple refinement of the public one; it is genuinely different.
    """
    theta = math.radians(COV_THETA)
    R     = np.array([[math.cos(theta), -math.sin(theta)],
                      [math.sin(theta),  math.cos(theta)]])
    return COV_SCALE * R @ S_z_pub @ R.T


# ============================================================
# Section 2: Plots
# ============================================================

def make_comparison_plot(records, t_man_s, N):
    """dv profile (obj1) per CDM, four methods."""
    import matplotlib.pyplot as plt

    n      = len(records)
    N_COLS = 3
    n_rows = math.ceil(n / N_COLS)
    fig, axes = plt.subplots(n_rows, N_COLS,
                             figsize=(6 * N_COLS, 4 * n_rows))
    axes  = np.array(axes).reshape(n_rows, N_COLS)
    t_min = t_man_s / 60.0

    for idx, rec in enumerate(records):
        ax = axes[idx // N_COLS, idx % N_COLS]

        dv1_pa, _ = unpack_U(rec["U_pa"], N)   # private AL (gold standard)
        dv1_qa, _ = unpack_U(rec["U_qa"], N)   # public AL (warm start)
        dv1_vw, _ = unpack_U(rec["U_vw"], N)   # var + priv + pub WS
        dv1_vc, _ = unpack_U(rec["U_vc"], N)   # var + priv + cold

        ax.plot(t_min, norm(dv1_pa, axis=1)*1e3, "o", mfc="none",
                mec="gray", ms=5, lw=0, label="AL (priv Sigma)")
        ax.stem(t_min, norm(dv1_qa, axis=1)*1e3, linefmt="C0-",
                markerfmt="C0D", basefmt=" ", label="AL (pub Sigma)")
        ax.stem(t_min, norm(dv1_vw, axis=1)*1e3, linefmt="C3-",
                markerfmt="C3s", basefmt=" ", label="Var priv+WS")
        ax.stem(t_min, norm(dv1_vc, axis=1)*1e3, linefmt="C2--",
                markerfmt="C2^", basefmt=" ", label="Var priv cold")

        def _t(ok): return "Y" if ok else "N"
        ax.set_title(
            f"{rec['name']}\n"
            f"prAL:{rec['f_pa']*1e3:.1f}  "
            f"pubAL:{rec['f_qa']*1e3:.1f}({_t(rec['ok_qa_priv'])})  "
            f"VW:{rec['f_vw']*1e3:.1f}({_t(rec['ok_vw'])})  "
            f"Vc:{rec['f_vc']*1e3:.1f}({_t(rec['ok_vc'])})  [mm/s]",
            fontsize=7)
        ax.set_xlabel("t before TCA [min]", fontsize=8)
        ax.set_ylabel(r"$\|\Delta v_1^{(k)}\|$ [mm/s]", fontsize=8)
        ax.legend(fontsize=6)
        ax.grid(True, alpha=0.3)

    for idx in range(n, n_rows * N_COLS):
        axes[idx // N_COLS, idx % N_COLS].set_visible(False)

    fig.suptitle(
        f"Private-covariance validation  "
        f"(COV_SCALE={COV_SCALE}, COV_THETA={COV_THETA} deg)\n"
        f"ok = feasible under PRIVATE Pc.  "
        f"pub AL ok(priv) shows gap motivating variational refinement.",
        fontsize=8, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = str(FIG_DIR / "cam_priv_cov_dv_profiles.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\n  Saved: {out}")
    plt.show()


def make_fuel_bar(names, f_pa, f_qa, f_vw, f_vc, ok_qa, ok_vw, ok_vc):
    """Grouped bar chart: all four methods."""
    import matplotlib.pyplot as plt

    x  = np.arange(len(names))
    bw = 0.2
    fig, ax = plt.subplots(figsize=(14, 5))

    ax.bar(x - 1.5*bw, f_pa, bw, label="AL (priv Sigma, gold)",  color="gray")
    b_qa = ax.bar(x - 0.5*bw, f_qa, bw, label="AL (pub Sigma, WS src)", color="C0")
    b_vw = ax.bar(x + 0.5*bw, f_vw, bw, label="Var priv+pub WS",    color="C3")
    b_vc = ax.bar(x + 1.5*bw, f_vc, bw, label="Var priv cold",       color="C2")

    for bars, oks in [(b_qa, ok_qa), (b_vw, ok_vw), (b_vc, ok_vc)]:
        for j, ok in enumerate(oks):
            if not ok:
                bars[j].set_color("darkorange"); bars[j].set_hatch("//")

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Total delta-v [mm/s]")
    ax.set_title(
        f"Private-covariance validation  "
        f"(COV_SCALE={COV_SCALE}, COV_THETA={COV_THETA} deg, "
        f"K={K_VAR}, sig={SIG_VAR*1e3:.0f}mm/s)\n"
        f"Orange/hatched = infeasible under private Pc")
    ax.legend(); ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    out = str(FIG_DIR / "cam_priv_cov_fuel.png")
    plt.savefig(out, dpi=150)
    print(f"  Saved: {out}")
    plt.show()


# ============================================================
# Section 3: Main
# ============================================================

def main():
    cdms, _, encounter_data, t_man_s, N = build(CDM_DIR)
    for ed in encounter_data:
        ed["pc_max"] = PC_MAX

    print("=" * 118)
    print(f"  Private-covariance validation:  "
          f"COV_SCALE={COV_SCALE}  COV_THETA={COV_THETA} deg  "
          f"K={K_VAR}  sig={SIG_VAR*1e3:.0f}mm/s  eta={ETA_VAR}")
    print("  All 'ok' columns judged by PRIVATE Pc.  "
          "pub AL / ok(priv) column shows constraint gap.")
    print("=" * 118)
    print(
        f"  {'CDM':24s}  {'f_prAL':>7s}  ||"
        f"  {'f_pubAL':>7s}  {'Pc_pub':>9s}  {'Pc_priv':>9s}  ok(pub)  ok(priv)  ||"
        f"  {'f_VW':>7s}  {'r_VW':>5s}  ok  {'ESS':>5s}  {'feas%':>5s}  ||"
        f"  {'f_Vc':>7s}  {'r_Vc':>5s}  ok  {'ESS':>5s}  {'feas%':>5s}"
    )
    print("  " + "-" * 116)

    records  = []
    names_all = []
    f_pa_a, f_qa_a, f_vw_a, f_vc_a = [], [], [], []
    ok_qa_a, ok_vw_a, ok_vc_a      = [], [], []

    for ed in encounter_data:
        name = ed["name"].replace("2026-05-14--", "").replace(".cdm", "")

        # Generate private covariance from public CDM covariance.
        S_z_pub  = ed["S_z"]
        S_z_priv = make_private_cov(S_z_pub)

        # Shared precompute.
        C        = assemble_C(ed["C1"], ed["C2"], N)
        base_per = make_base_per(ed, N)
        Q_priv, m_min2_priv = precompute_mahal(S_z_priv, ed["R"], ed["pc_max"])

        # 1. Private AL (gold standard).
        res_pa = solve_mahal_al(ed, N, S_z_priv)

        # 2. Public AL (warm-start source).
        res_qa = solve_mahal_al(ed, N, S_z_pub)
        # Check public AL solution against the private Pc constraint.
        mu_z_qa      = ed["mu_z0"] + C @ res_qa["U"]
        pc_qa_priv   = compute_pc(mu_z_qa, S_z_priv, ed["R"])
        ok_qa_priv   = pc_qa_priv <= ed["pc_max"]

        # Temperature scaled to the public AL fuel (public data only).
        lam_v = LAM_REL_VAR * res_qa["fuel"]

        # 3. Var priv + public warm start.
        res_vw = estimate_var_mahal(
            ed, N, C, base_per, lam_v, SEED_VAR, Q_priv, m_min2_priv,
            S_z=S_z_priv, U_center=res_qa["U"])

        # 4. Var priv + cold start.
        res_vc = estimate_var_mahal(
            ed, N, C, base_per, lam_v, SEED_VAR, Q_priv, m_min2_priv,
            S_z=S_z_priv, U_center=None)

        def _t(ok): return "Y" if ok else "N"
        r_vw = res_vw["fuel"] / res_pa["fuel"]
        r_vc = res_vc["fuel"] / res_pa["fuel"]

        print(
            f"  {name:24s}  {res_pa['fuel']*1e3:7.2f}  ||"
            f"  {res_qa['fuel']*1e3:7.2f}  {res_qa['pc']:9.3e}"
            f"  {pc_qa_priv:9.3e}  {_t(res_qa['ok']):^7s}  {_t(ok_qa_priv):^8s}  ||"
            f"  {res_vw['fuel']*1e3:7.2f}  {r_vw:5.3f}  {_t(res_vw['ok'])}"
            f"  {res_vw['ess_K']:5.3f}  {res_vw['feas_frac']*100:5.1f}  ||"
            f"  {res_vc['fuel']*1e3:7.2f}  {r_vc:5.3f}  {_t(res_vc['ok'])}"
            f"  {res_vc['ess_K']:5.3f}  {res_vc['feas_frac']*100:5.1f}"
        )

        records.append({
            "name"     : name,
            "U_pa"     : res_pa["U"],     "f_pa": res_pa["fuel"],
            "U_qa"     : res_qa["U"],     "f_qa": res_qa["fuel"],
            "ok_qa_pub": res_qa["ok"],    "ok_qa_priv": ok_qa_priv,
            "U_vw"     : res_vw["hat_U"], "f_vw": res_vw["fuel"],
            "ok_vw"    : res_vw["ok"],
            "U_vc"     : res_vc["hat_U"], "f_vc": res_vc["fuel"],
            "ok_vc"    : res_vc["ok"],
        })
        names_all.append(name)
        f_pa_a.append(res_pa["fuel"] * 1e3)
        f_qa_a.append(res_qa["fuel"] * 1e3)
        f_vw_a.append(res_vw["fuel"] * 1e3)
        f_vc_a.append(res_vc["fuel"] * 1e3)
        ok_qa_a.append(ok_qa_priv)
        ok_vw_a.append(res_vw["ok"])
        ok_vc_a.append(res_vc["ok"])

    print("  " + "-" * 116)
    n = len(encounter_data)
    for tag, ok_a, f_a in [
        ("AL (pub Sigma) / priv feas", ok_qa_a, f_qa_a),
        ("Var priv + pub WS     ", ok_vw_a, f_vw_a),
        ("Var priv cold         ", ok_vc_a, f_vc_a),
    ]:
        mr = np.mean([fa / fp for fa, fp in zip(f_a, f_pa_a)])
        print(f"  {tag}: feasible {sum(ok_a)}/{n}   mean ratio vs priv AL: {mr:.4f}")

    print(f"\n  Key: if AL (pub Sigma) / ok(priv) is 'N', the public warm start alone")
    print(f"       is insufficient -- the variational refinement with private Sigma is needed.")

    make_comparison_plot(records, t_man_s, N)
    make_fuel_bar(names_all, f_pa_a, f_qa_a, f_vw_a, f_vc_a,
                  ok_qa_a, ok_vw_a, ok_vc_a)


if __name__ == "__main__":
    main()
