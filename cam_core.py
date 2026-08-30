"""
cam_core.py -- Canonical Mahalanobis / variational toolkit for CAM.
==================================================================
Single source of truth for the constant-density (Mahalanobis) CAM machinery
shared by the driver scripts (cam_private_cov_validation.py, cam_encrypted.py,
cam_enc_figures.py).

Builds on ca_core.py (parse/propagate/Pc/geometry). Everything here uses the
constant-density approximation of Pc, under which Pc <= Pc_max is equivalent to
a Mahalanobis keep-out  m^2(mu_z) >= m_min2  (see pc_approx / precompute_mahal).
This is the encryption-friendly structure targeted for the encrypted transcription.

Contents
--------
    precompute_mahal()         Q = S_z^{-1} (2x2 closed form) and m_min2.
    pc_approx()                Constant-density Pc approximation.
    mahalanobis_threshold()    m_min2 such that Pc^cd <= Pc_max  <=>  m^2 >= m_min2.
    al_obj_grad()              AL objective + gradient (Mahalanobis constraint).
    solve_mahal_al()           Full augmented-Lagrangian solve (explicit S_z).
    warm_start_single_al_iter() One public AL inner solve -> warm-start center.
    plain_fuel()               Smooth fuel surrogate (public; no covariance).
    apply_threshold()          Group sparsification of a maneuver.
    violation_mahal()          Normalized feasibility violation score s(U).
    estimate_var_mahal()       Self-normalized IS variational estimator.
    make_base_per()            Per-burn fuel weights from lever arms.
"""

import math
import pickle
import numpy as np
from numpy.linalg import norm
from pathlib import Path
from scipy.optimize import minimize

from ca_core import (
    build, compute_pc, assemble_C, unpack_U, mu_z_of_U,
    make_weights, PC_MAX, DV_MAX,
)
from ca_gradient import aug_lagrangian   # exact-Pc AL reference solver

PROJECT_ROOT = Path(__file__).resolve().parent
CACHE_DIR    = PROJECT_ROOT / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ---- AL hyper-parameters (Mahalanobis Pc AL) ----
SAFETY   = 0.97     # deflation of m_min2 to absorb constant-density Pc bias
RHO0     = 1e4
RHO_GROW = 2.0
MU_P     = 1e4
EPS_SM   = 1e-8
K_OUT    = 50
K_IN     = 500
F_TOL    = 1e-14
G_TOL    = 1e-9

# ---- Variational hyper-parameters ----
K_VAR       = 10000
SIG_VAR     = 1e-3      # 1 mm/s sampling width
ETA_VAR     = 100.0     # feasibility-weight sharpness
LAM_REL_VAR = 1.0       # temperature relative to reference fuel (driver may override)
THRESH_VAR  = 5e-5      # 0.05 mm/s post-processing threshold
TAU_S_VAR   = 0.0       # violation threshold correction
SEED_VAR    = 0


# ============================================================
# Mahalanobis precompute (once per CDM)
# ============================================================

def precompute_mahal(S_z, R, pc_max):
    """Q = S_z^{-1} (2x2 closed form); m_min2 with SAFETY deflation."""
    a, b, c = S_z[0, 0], S_z[0, 1], S_z[1, 1]
    det    = a * c - b * b
    Q      = np.array([[c, -b], [-b, a]]) / det
    m_min2 = 2.0 * math.log(R * R / (2.0 * pc_max * SAFETY * math.sqrt(det)))
    return Q, m_min2


def pc_approx(mu_z, S_z, R):
    """
    Constant-density (small hard-body-radius) approximation of Pc:
        Pc ~= (R^2 / (2 sqrt(det S_z))) * exp(-1/2 * m^2),
        m^2 = mu_z^T S_z^{-1} mu_z.
    The 2x2 inverse/determinant are closed form -- the cheap, HE-friendly
    structure: one reciprocal of det and a depth-one quadratic form.
    """
    a, b, c = S_z[0, 0], S_z[0, 1], S_z[1, 1]
    det = a * c - b * b
    x, y = mu_z[0], mu_z[1]
    m2 = (c * x * x - 2.0 * b * x * y + a * y * y) / det
    return (R * R / (2.0 * np.sqrt(det))) * np.exp(-0.5 * m2)


def mahalanobis_threshold(S_z, R, pc_max):
    """
    Threshold M2 such that, under the constant-density approximation,
    Pc <= pc_max is exactly equivalent to m^2 >= M2. (No SAFETY deflation;
    that is applied separately in precompute_mahal for the solver.)
    """
    a, b, c = S_z[0, 0], S_z[0, 1], S_z[1, 1]
    det = a * c - b * b
    return 2.0 * math.log(R * R / (2.0 * pc_max * math.sqrt(det)))


# ============================================================
# Augmented-Lagrangian solver (Mahalanobis constraint)
# ============================================================

def al_obj_grad(U, lam, rho, w_per, mu_z0, C, Q, m_min2, N):
    """J = tilde_f + lam*h + (rho/2)*h^2 + penalty_dv.  grad_U h = -2 C^T Q mu_z."""
    dv1, dv2 = unpack_U(U, N)
    dvs  = np.vstack([dv1, dv2])
    sq   = np.einsum("ij,ij->i", dvs, dvs) + EPS_SM
    sm   = np.sqrt(sq)
    fuel = np.dot(w_per, sm)

    mu_z = mu_z0 + C @ U
    m2   = float(mu_z @ Q @ mu_z)
    h    = m_min2 - m2

    n_dv = norm(dvs, axis=1)
    vv   = np.maximum(n_dv - DV_MAX, 0.0)

    J = fuel + lam * h + 0.5 * rho * h * h + MU_P * np.dot(vv, vv)

    g = np.zeros(6 * N)
    for i in range(2 * N):
        g[3*i:3*(i+1)] = w_per[i] * dvs[i] / sm[i]
        if vv[i] > 0.0 and n_dv[i] > 1e-14:
            g[3*i:3*(i+1)] += 2.0 * MU_P * vv[i] * dvs[i] / n_dv[i]
    g += (lam + rho * h) * (-2.0 * (C.T @ (Q @ mu_z)))

    return J, g


def solve_mahal_al(ed, N, S_z=None):
    """
    Full augmented Lagrangian (K_OUT dual-ascent steps). Cold start U = 0.
    S_z selects which covariance the constraint uses; defaults to ed["S_z"].
    Feasibility verified via compute_pc with the same S_z.
    """
    S_z   = ed["S_z"] if S_z is None else S_z
    C     = assemble_C(ed["C1"], ed["C2"], N)
    w_per = make_base_per(ed, N)
    mu_z0     = ed["mu_z0"]
    Q, m_min2 = precompute_mahal(S_z, ed["R"], ed["pc_max"])

    lam, rho = 0.0, RHO0
    U        = np.zeros(6 * N)
    n_outer  = 0

    for _ in range(K_OUT):
        n_outer += 1
        res = minimize(
            fun=lambda U_: al_obj_grad(U_, lam, rho, w_per, mu_z0, C, Q, m_min2, N),
            x0=U, method="L-BFGS-B", jac=True,
            options={"maxiter": K_IN, "ftol": F_TOL, "gtol": G_TOL},
        )
        U    = res.x
        mu_z = mu_z0 + C @ U
        h    = m_min2 - float(mu_z @ Q @ mu_z)
        lam  = max(lam + rho * h, 0.0)
        rho *= RHO_GROW
        if h <= 0.0 and lam < 1e-12:
            break

    mu_z_f   = mu_z0 + C @ U
    pc_f     = compute_pc(mu_z_f, S_z, ed["R"])
    dv1, dv2 = unpack_U(U, N)
    fuel_f   = sum(norm(dv1[k]) for k in range(N)) + sum(norm(dv2[k]) for k in range(N))
    return {
        "U": U, "pc": pc_f, "fuel": fuel_f,
        "ok": pc_f <= ed["pc_max"],
        "m2": float(mu_z_f @ Q @ mu_z_f), "m_min2": m_min2, "n_outer": n_outer,
    }


def warm_start_single_al_iter(w_per, mu_z0, C, Q, m_min2, N):
    """
    One inner L-BFGS-B solve of min tilde_f + (RHO0/2)*h^2 from U = 0.
    Uses only public CDM data.  Result sits near the Mahalanobis boundary.
    """
    res = minimize(
        fun=lambda U_: al_obj_grad(U_, 0.0, RHO0, w_per, mu_z0, C, Q, m_min2, N),
        x0=np.zeros(6 * N), method="L-BFGS-B", jac=True,
        options={"maxiter": K_IN, "ftol": F_TOL, "gtol": G_TOL},
    )
    return res.x


# ============================================================
# Variational estimator
# ============================================================

def plain_fuel(U, base_per, N):
    """Smooth fuel surrogate sum_i base_per_i sqrt(||dv_i||^2 + eps). Public."""
    dv1, dv2 = unpack_U(U, N)
    norms = norm(np.vstack([dv1, dv2]), axis=1)
    sm    = np.sqrt(norms**2 + EPS_SM)
    return float(np.dot(base_per, sm)), norms


def apply_threshold(U, N, tau):
    """Zero out burn slots with ||dv_i^(k)|| < tau (group sparsification)."""
    dv1, dv2 = unpack_U(U, N)
    for dv in (dv1, dv2):
        for k in range(N):
            if norm(dv[k]) < tau:
                dv[k] = 0.0
    return np.concatenate([dv1.ravel(), dv2.ravel()])


def violation_mahal(U, ed, N, C, Q, m_min2):
    """s(U) = (1/2)[-g]_+ + sum[||dv||^2/dv_max^2 - 1]_+, g = m^2 - m_min2."""
    mu_z = mu_z_of_U(U, ed["mu_z0"], C)
    m2   = float(mu_z @ Q @ mu_z)
    g    = m2 - m_min2
    g_pc = 0.5 * max(-g, 0.0)
    dv1, dv2 = unpack_U(U, N)
    norms = norm(np.vstack([dv1, dv2]), axis=1)
    return g_pc + np.maximum(norms**2 / DV_MAX**2 - 1.0, 0.0).sum()


def estimate_var_mahal(ed, N, C, base_per, lam, seed, Q, m_min2,
                       S_z=None, U_center=None):
    """
    Self-normalized importance-sampling estimator with log-probability
    Mahalanobis violation.  Q and m_min2 encode the constraint covariance;
    S_z (default ed["S_z"]) is used only for the exact-Pc feasibility check
    at the returned maneuver.  U_center=None -> cold start (U=0); array -> warm.
    """
    S_z    = ed["S_z"] if S_z is None else S_z
    rng    = np.random.default_rng(seed)
    dim    = 6 * N
    center = U_center if U_center is not None else np.zeros(dim)
    X      = center[None, :] + SIG_VAR * rng.standard_normal((K_VAR, dim))

    f_vals = np.empty(K_VAR)
    s_vals = np.empty(K_VAR)
    for k in range(K_VAR):
        f_vals[k], _ = plain_fuel(X[k], base_per, N)
        s_vals[k]    = violation_mahal(X[k], ed, N, C, Q, m_min2)

    s_bar  = np.maximum(s_vals - TAU_S_VAR, 0.0)
    log_w  = -f_vals / lam - ETA_VAR * s_bar
    log_w -= log_w.max()
    w      = np.exp(log_w)
    w_sum  = w.sum()
    hat_U  = (X * w[:, None]).sum(axis=0) / w_sum
    hat_U  = apply_threshold(hat_U, N, THRESH_VAR)

    mu_hat   = mu_z_of_U(hat_U, ed["mu_z0"], C)
    pc_exact = compute_pc(mu_hat, S_z, ed["R"])
    _, norms = plain_fuel(hat_U, base_per, N)
    return {
        "hat_U"    : hat_U,
        "pc"       : pc_exact,
        "fuel"     : norms.sum(),
        "ok"       : pc_exact <= ed["pc_max"],
        "ess_K"    : float(w_sum**2 / np.dot(w, w) / K_VAR),
        "feas_frac": float(np.mean(s_vals <= TAU_S_VAR)),
    }


# ============================================================
# Shared helper
# ============================================================

def make_base_per(ed, N, gamma=0.0):
    """Per-burn fuel weights (one scalar per burn slot) from lever arms."""
    w = make_weights(ed["lev1"], ed["lev2"], N, gamma=gamma)
    return np.concatenate([w[:3*N].reshape(N, 3).mean(axis=1),
                            w[3*N:].reshape(N, 3).mean(axis=1)])


# ============================================================
# Exact-Pc augmented-Lagrangian reference (Mode D, cached)
# ============================================================
# The (expensive, deterministic) exact-Pc AL solve is cached in memory and on
# disk so it is computed once and reused. A cache entry is trusted only if its
# pc_max and nominal geometry (mu_z0) match the current request; delete
# cache/ca_gradient_reference.pkl to invalidate everything.

REF_CACHE_PATH   = CACHE_DIR / "ca_gradient_reference.pkl"
_REF_CACHE       = {}
_REF_DISK_LOADED = False


def _ref_disk_load():
    """Load the on-disk reference cache into _REF_CACHE once per process."""
    global _REF_DISK_LOADED
    if _REF_DISK_LOADED:
        return
    if REF_CACHE_PATH.exists():
        try:
            with open(REF_CACHE_PATH, "rb") as f:
                _REF_CACHE.update(pickle.load(f))
        except Exception as e:
            print(f"  [ref cache] could not read {REF_CACHE_PATH}: {e}")
    _REF_DISK_LOADED = True


def _ref_disk_save():
    """Persist _REF_CACHE to disk."""
    try:
        with open(REF_CACHE_PATH, "wb") as f:
            pickle.dump(_REF_CACHE, f)
    except Exception as e:
        print(f"  [ref cache] could not write {REF_CACHE_PATH}: {e}")


def aug_lagrangian_reference(ed, N):
    """
    Ground-truth maneuver via the exact-Pc augmented Lagrangian solver (hard
    Pc <= pc_max). Returns (pc_ref, fuel_ref [m/s], U_ref). Cached in memory
    and on disk, keyed by ed["name"] and validated against pc_max + mu_z0.
    """
    _ref_disk_load()
    key = ed["name"]

    entry = _REF_CACHE.get(key)
    if entry is not None:
        same_pcmax = np.isclose(entry["pc_max"], ed["pc_max"], rtol=0, atol=0)
        same_geom  = (entry["mu_z0"].shape == ed["mu_z0"].shape and
                      np.allclose(entry["mu_z0"], ed["mu_z0"]))
        if same_pcmax and same_geom:
            return entry["pc_ref"], entry["fuel_ref"], entry["U_ref"]

    # Cache miss or stale -> solve and store.
    U_ref, _ = aug_lagrangian(
        ed["mu_z0"], ed["S_z"], ed["C1"], ed["C2"],
        ed["R"], N, ed["lev1"], ed["lev2"], pc_max=ed["pc_max"])

    C        = assemble_C(ed["C1"], ed["C2"], N)
    pc_ref   = compute_pc(mu_z_of_U(U_ref, ed["mu_z0"], C), ed["S_z"], ed["R"])
    dv1, dv2 = unpack_U(U_ref, N)
    fuel_ref = (sum(norm(dv1[k]) for k in range(N)) +
                sum(norm(dv2[k]) for k in range(N)))

    _REF_CACHE[key] = {
        "pc_ref": pc_ref, "fuel_ref": fuel_ref, "U_ref": U_ref,
        "pc_max": ed["pc_max"], "mu_z0": ed["mu_z0"].copy(),
    }
    _ref_disk_save()
    return pc_ref, fuel_ref, U_ref
