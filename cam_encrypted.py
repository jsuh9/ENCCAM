"""
cam_encrypted.py -- Phase 1: plaintext reference of the encrypted CAM protocol.
==============================================================================
Validates the public/private factorization of the variational estimator
(cam_core.estimate_var_mahal) used by the encrypted protocol, BEFORE any CKKS
backend.  Two checks:

  (A) Decomposition exactness.  With the exact tilt g, the factored estimator
      hat_U = sum_j (c^(j) U^(j)) g(u^(j)) / sum_j c^(j) g(u^(j))
      must reproduce cam_core.estimate_var_mahal to machine precision, where
        c^(j)   = exp(-(f^(j)/lam + eta * g_dv^(j)))   [PUBLIC]
        u^(j)   = m_min2 - <a^(j), q>                  [private via q, m_min2]
        g(u)    = exp(-(eta/2)[u]_+)                   [the only nonlinearity]
        a^(j)   = ((mu1)^2, 2 mu1 mu2, (mu2)^2),  q = (Q11, Q12, Q22)
      Only q and m_min2 touch the private covariance; g is univariate.

  (B) Polynomial approximability of g.  g is approximated by a degree-d
      Chebyshev polynomial on the (public) working interval of u, and we report
      the resulting error in hat_U and the feasibility of the maneuver.  This
      sets the polynomial degree -> multiplicative depth for the CKKS backend.

No encrypted division is needed anywhere: q = Sigma_z^{-1} and m_min2 are
supplied pre-inverted, and the single self-normalizer is a plaintext reciprocal.

Run (acc2027 env):
    python cam_encrypted.py
"""

import numpy as np
from numpy.linalg import norm
from numpy.polynomial import chebyshev as C
from pathlib import Path

from ca_core import build, compute_pc, assemble_C, unpack_U, PC_MAX, DV_MAX
from cam_core import (
    aug_lagrangian_reference, precompute_mahal, make_base_per,
    warm_start_single_al_iter, estimate_var_mahal, solve_mahal_al,
    plain_fuel, apply_threshold,
    SIG_VAR, ETA_VAR, THRESH_VAR, SEED_VAR, LAM_REL_VAR, K_VAR,
)
from cam_private_cov_validation import make_private_cov, COV_SCALE, COV_THETA

CDM_DIR = Path(__file__).resolve().parent / "cdm"


# ============================================================
# Public offline artifacts (no private covariance involved)
# ============================================================
def public_artifacts(ed, N, C, base_per, lam, seed, U_center, k=K_VAR):
    """
    Draw the same samples as estimate_var_mahal and form the PUBLIC per-sample
    quantities: the feature a^(j) for the quadratic form, and the public weight
    c^(j) = exp(-(f^(j)/lam + eta * g_dv^(j))) (fuel + inactive dv-box term).
    Returns X (k,dim), a (k,3), c (k,).
    """
    rng    = np.random.default_rng(seed)
    dim    = 6 * N
    center = U_center if U_center is not None else np.zeros(dim)
    X      = center[None, :] + SIG_VAR * rng.standard_normal((k, dim))

    # mu_z^(j) = mu_z0 + C X^(j)  (public geometry)
    mu = ed["mu_z0"][None, :] + X @ C.T                       # (k,2)
    a  = np.column_stack([mu[:, 0]**2, 2*mu[:, 0]*mu[:, 1], mu[:, 1]**2])

    # public fuel f^(j) and public dv-box violation g_dv^(j)
    dv     = X.reshape(k, 2*N, 3)
    burn   = norm(dv, axis=2)                                  # (k,2N)
    fuel   = (np.sqrt(burn**2 + 1e-8) * base_per[None, :]).sum(axis=1)
    g_dv   = np.maximum(burn**2 / DV_MAX**2 - 1.0, 0.0).sum(axis=1)

    expo   = -(fuel / lam + ETA_VAR * g_dv)
    c      = np.exp(expo - expo.max())                         # scale cancels in ratio
    return X, a, c


def export_all(out_path="cache/enc_demo.npz", k_demo=1024):
    """
    Export public + private artifacts for ALL conjunctions (k_demo samples each)
    so the CKKS consumer (cam_ckks.py, cdc26 env) can run the encrypted estimator
    per conjunction. Arrays are stacked along axis 0 (n_cdm).
    """
    cdms, _, encounter_data, _, N = build(CDM_DIR, verbose=False)
    for ed in encounter_data:
        ed["pc_max"] = PC_MAX

    # Privacy split: the warm start and temperature use only the PUBLIC (CDM)
    # covariance; the encrypted constraint uses each operator's PRIVATE covariance
    # (synthesized from the public one by make_private_cov). Feasibility is judged
    # by the PRIVATE Pc downstream.
    print(f"  Private covariance: scale={COV_SCALE}, rotate={COV_THETA} deg")
    A, Cc, Xx, Qv, Mm, Uu, Sp, names = [], [], [], [], [], [], [], []
    for ed in encounter_data:
        C_mat = assemble_C(ed["C1"], ed["C2"], N)
        base_per = make_base_per(ed, N)
        S_pub  = ed["S_z"]
        S_priv = make_private_cov(S_pub)

        # public-only: warm start (one AL iteration) and temperature lambda
        Q_pub, m_min2_pub = precompute_mahal(S_pub, ed["R"], ed["pc_max"])
        _, f_ex, _ = aug_lagrangian_reference(ed, N)        # public reference fuel
        lam = LAM_REL_VAR * f_ex
        U_ws = warm_start_single_al_iter(base_per, ed["mu_z0"], C_mat, Q_pub, m_min2_pub, N)

        # private: the encrypted constraint
        Q_priv, m_min2_priv = precompute_mahal(S_priv, ed["R"], ed["pc_max"])
        X, a, c = public_artifacts(ed, N, C_mat, base_per, lam, SEED_VAR, U_ws, k=k_demo)
        q_vec = np.array([Q_priv[0, 0], Q_priv[0, 1], Q_priv[1, 1]])
        A.append(a); Cc.append(c); Xx.append(X); Qv.append(q_vec)
        Mm.append(m_min2_priv); Uu.append(m_min2_priv - a @ q_vec); Sp.append(S_priv)
        names.append(ed["name"].replace("2026-05-14--", "").replace(".cdm", ""))
        print(f"  {names[-1]:22s}  u-range [{Uu[-1].min():+.2f},{Uu[-1].max():+.2f}]")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, a=np.array(A), c=np.array(Cc), X=np.array(Xx),
             q_vec=np.array(Qv), m_min2=np.array(Mm), u_plain=np.array(Uu),
             S_priv=np.array(Sp), eta=ETA_VAR, N=N, dim=6*N, thresh=THRESH_VAR,
             names=np.array(names))
    print(f"  Exported {len(names)} conjunctions x {k_demo} samples (private cov) -> {out_path}")
    allu = np.concatenate(Uu)
    print(f"  GLOBAL deficit range across all conjunctions: "
          f"[{allu.min():+.2f}, {allu.max():+.2f}]  (use to set the public interval)")


# ============================================================
# Factored estimator (the protocol arithmetic)
# ============================================================
def g_exact(u):
    """The tilt nonlinearity g(u) = exp(-(eta/2)[u]_+)."""
    return np.exp(-(ETA_VAR / 2.0) * np.maximum(u, 0.0))


def cheb_approx(u_lo, u_hi, deg, n_grid=4000):
    """Least-squares degree-d Chebyshev fit of g on [u_lo, u_hi]."""
    grid = np.linspace(u_lo, u_hi, n_grid)
    series = C.Chebyshev.fit(grid, g_exact(grid), deg, domain=[u_lo, u_hi])
    err = np.max(np.abs(series(grid) - g_exact(grid)))
    return series, err


def protocol_estimate(ed, N, C_mat, X, a, c, Q, m_min2, g_eval):
    """hat_U via the factored estimator using g_eval (exact or polynomial)."""
    q_vec = np.array([Q[0, 0], Q[0, 1], Q[1, 1]])
    m2    = a @ q_vec                                          # <a^(j), q>
    u     = m_min2 - m2
    w     = c * g_eval(u)
    hat_U = (X * w[:, None]).sum(axis=0) / w.sum()
    hat_U = apply_threshold(hat_U, N, THRESH_VAR)
    pc    = compute_pc(ed["mu_z0"] + C_mat @ hat_U, ed["S_z"], ed["R"])
    dv1, dv2 = unpack_U(hat_U, N)
    fuel  = sum(norm(dv1[k]) for k in range(N)) + sum(norm(dv2[k]) for k in range(N))
    return hat_U, pc, fuel, u


# ============================================================
# Validation
# ============================================================
def main():
    cdms, _, encounter_data, t_man_s, N = build(CDM_DIR, verbose=False)
    for ed in encounter_data:
        ed["pc_max"] = PC_MAX

    degrees = [5, 9, 15, 25]
    print("=" * 100)
    print("  Phase-1 plaintext protocol validation  "
          f"(K={K_VAR}, eta={ETA_VAR}, sig={SIG_VAR*1e3:.1f}mm/s)")
    print("=" * 100)
    print(f"  {'CDM':22s}  {'u-range':>18s}  {'||dU||_exact':>12s}  "
          f"{'deg':>3s}  {'gErr':>8s}  {'||dU||_poly':>11s}  {'Pc_poly':>9s}  ok")
    print("  " + "-" * 96)

    worst_exact = 0.0
    for ed in encounter_data:
        name = ed["name"].replace("2026-05-14--", "").replace(".cdm", "")[:22]
        C_mat = assemble_C(ed["C1"], ed["C2"], N)
        base_per = make_base_per(ed, N)
        Q, m_min2 = precompute_mahal(ed["S_z"], ed["R"], ed["pc_max"])
        _, f_ex, _ = aug_lagrangian_reference(ed, N)
        lam = LAM_REL_VAR * f_ex
        U_ws = warm_start_single_al_iter(base_per, ed["mu_z0"], C_mat, Q, m_min2, N)

        # Reference: the exact plaintext estimator.
        ref = estimate_var_mahal(ed, N, C_mat, base_per, lam, SEED_VAR, Q, m_min2,
                                 U_center=U_ws)
        U_ref = ref["hat_U"]

        # Public artifacts + decomposition with EXACT g.
        X, a, c = public_artifacts(ed, N, C_mat, base_per, lam, SEED_VAR, U_ws)
        U_ex, pc_ex, _, u = protocol_estimate(ed, N, C_mat, X, a, c, Q, m_min2, g_exact)
        dU_exact = norm(U_ex - U_ref)
        worst_exact = max(worst_exact, dU_exact)

        u_lo, u_hi = u.min(), u.max()
        for di, deg in enumerate(degrees):
            series, gerr = cheb_approx(u_lo, u_hi, deg)
            U_poly, pc_poly, _, _ = protocol_estimate(
                ed, N, C_mat, X, a, c, Q, m_min2, lambda uu: series(uu))
            dU_poly = norm(U_poly - U_ref)
            ok = "Y" if pc_poly <= ed["pc_max"] else "N"
            if di == 0:
                print(f"  {name:22s}  [{u_lo:+.4f},{u_hi:+.4f}]  {dU_exact:12.2e}  "
                      f"{deg:3d}  {gerr:8.2e}  {dU_poly:11.2e}  {pc_poly:9.2e}  {ok}")
            else:
                print(f"  {'':22s}  {'':>18s}  {'':>12s}  "
                      f"{deg:3d}  {gerr:8.2e}  {dU_poly:11.2e}  {pc_poly:9.2e}  {ok}")

    print("  " + "-" * 96)
    print(f"  Decomposition check: worst ||hat_U_exact - hat_U_ref|| = {worst_exact:.2e}"
          f"  ({'PASS' if worst_exact < 1e-9 else 'INVESTIGATE'})")


def check_enc(result_path="cache/enc_result.npz", demo_path="cache/enc_demo.npz"):
    """Feasibility judged by the PRIVATE Pc; gold = private-covariance AL optimum."""
    r = np.load(result_path, allow_pickle=True)
    U_enc, U_ex, names = r["U_enc"], r["U_ex"], r["names"]
    times = r["times"] if "times" in r.files else np.full(len(names), np.nan)
    S_priv_all = np.load(demo_path, allow_pickle=True)["S_priv"]

    cdms, _, encounter_data, _, N = build(CDM_DIR, verbose=False)
    for ed in encounter_data:
        ed["pc_max"] = PC_MAX

    def fuel(U):
        d1, d2 = unpack_U(U, N)
        return (norm(d1, axis=1).sum() + norm(d2, axis=1).sum()) * 1e3

    print("=" * 100)
    print(f"  Encrypted variational CAM, PRIVATE covariance  (Pc judged by private Pc, Pc_max={PC_MAX:.0e})")
    print("=" * 100)
    print(f"  {'CDM':22s}  {'Pc_enc':>10s}  ok  {'fuel_enc':>9s}  {'fuel_gold':>9s}  "
          f"{'r_gold':>6s}  {'||dU_fid||':>10s}  {'t[s]':>6s}")
    print("  " + "-" * 90)
    n_feas = 0; ratios = []
    for i, ed in enumerate(encounter_data):
        S_priv = S_priv_all[i]
        C_mat = assemble_C(ed["C1"], ed["C2"], N)
        pc_e = compute_pc(ed["mu_z0"] + C_mat @ U_enc[i], S_priv, ed["R"])
        res_gold = solve_mahal_al(ed, N, S_priv)            # private-cov AL optimum
        fe, fg = fuel(U_enc[i]), fuel(res_gold["U"])
        ok = pc_e <= PC_MAX; n_feas += ok; ratios.append(fe/fg)
        print(f"  {str(names[i]):22s}  {pc_e:10.3e}  {'Y' if ok else 'N':>2s}  "
              f"{fe:9.2f}  {fg:9.2f}  {fe/fg:6.3f}  {norm(U_enc[i]-U_ex[i]):10.2e}  {times[i]:6.1f}")
    print("  " + "-" * 90)
    print(f"  feasible (encrypted, private Pc): {n_feas}/{len(names)}   "
          f"mean enc/private-AL fuel ratio: {np.mean(ratios):.4f}")
    print("  (||dU_fid|| = encrypted vs plaintext-variational: CKKS fidelity)")


if __name__ == "__main__":
    import sys
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "export":
        export_all()
    elif cmd == "check":
        check_enc()
    else:
        main()
