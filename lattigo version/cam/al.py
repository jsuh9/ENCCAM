"""Plaintext CAM baseline: manuscript Eqs. (7)--(9), integrated disk risk."""

import numpy as np
from scipy.optimize import minimize

from cam.orbit import load_encounters, compute_pc, grad_pc


def private_covariance(public, scale=0.83, angle_deg=25.0):
    """Rotate the joint encounter-plane covariance and scale its eigenvalues."""
    if not np.isfinite(scale) or scale <= 0 or not np.isfinite(angle_deg):
        raise ValueError("Covariance scale must be positive and angle finite")
    angle = np.deg2rad(angle_deg)
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    return scale * rotation @ public @ rotation.T


def prepare_cases(
    cdm_dir,
    horizon_min=300,
    interval_min=10,
    radius_m=20,
    covariance_scale=0.83,
    covariance_angle_deg=25,
    maneuverable=None,
):
    """Read CDMs, propagate nominal STMs, and assemble public/private case data."""
    if not 0 < interval_min <= horizon_min:
        raise ValueError("Require 0 < interval_min <= horizon_min")
    times = np.arange(-60 * horizon_min, 0.0, 60 * interval_min)
    n = len(times)
    cases = load_encounters(cdm_dir, times, radius_m)
    for case in cases:
        case["maneuver_times"] = times.copy()
        enabled = (maneuverable or {}).get(case["id"], (True, True))
        if len(enabled) != 2:
            raise ValueError("Specify one maneuver permission per spacecraft")
        case["active"] = np.repeat(np.asarray(enabled, dtype=bool), 3 * n)
        case["private"] = private_covariance(
            case["public"], covariance_scale, covariance_angle_deg
        )
    return cases, times, n


def risk_and_gradient(y, case, covariance, pc_max, dv_scale):
    """Evaluate h=Pc/Pc_max-1 and its gradient in scaled active variables y."""
    mapping = dv_scale * case["C"][:, case["active"]]
    mu = case["mu0"] + mapping @ y
    pc = compute_pc(mu, covariance, case["radius"])
    gradient = mapping.T @ grad_pc(mu, covariance, case["radius"]) / pc_max
    return pc / pc_max - 1, gradient, pc


def al_value_gradient(y, multiplier, penalty, case, covariance, pc_max, dv_scale):
    """Positive-part inequality AL and analytical gradient, manuscript (8b), (9)."""
    h, dh, _ = risk_and_gradient(y, case, covariance, pc_max, dv_scale)
    positive = max(multiplier + penalty * h, 0.0)
    value = y @ y + (positive**2 - multiplier**2) / (2 * penalty)
    gradient = 2 * y + positive * dh
    return float(value), gradient


def solve_al(
    case,
    covariance,
    pc_max=1e-4,
    dv_scale=1e-3,
    penalty=1.0,
    max_outer=500,
    max_inner=1000,
    kkt_tol=1e-6,
):
    """Solve the scaled inequality AL with fixed penalty and L-BFGS-B.

    delta_v=dv_scale*y, h=Pc/Pc_max-1. Disabled-object burns remain zero.
    """
    y = np.zeros(np.count_nonzero(case["active"]))
    multiplier = 0.0
    history = []
    initial_pc = compute_pc(case["mu0"], covariance, case["radius"])
    converged = initial_pc <= pc_max
    for outer in range(max_outer):
        if converged or not y.size:
            break
        inner = minimize(
            al_value_gradient,
            y,
            args=(multiplier, penalty, case, covariance, pc_max, dv_scale),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": max_inner, "ftol": 1e-14, "gtol": 1e-10, "maxls": 50},
        )
        y = inner.x
        h, dh, pc = risk_and_gradient(y, case, covariance, pc_max, dv_scale)
        multiplier = max(multiplier + penalty * h, 0.0)  # Manuscript Eq. (8e).
        stationarity = np.linalg.norm(2 * y + multiplier * dh, ord=np.inf)
        complementarity = abs(multiplier * h)
        # KKT convergence is numerical; strict feasibility is reported separately.
        # Requiring a floating point boundary value to approach from below can
        # otherwise waste all 500 iterations on an already stationary solution.
        converged = (
            h <= kkt_tol and stationarity <= kkt_tol and complementarity <= kkt_tol
        )
        history.append(
            {
                "iteration": outer + 1,
                "pc": pc,
                "stationarity": stationarity,
                "complementarity": complementarity,
                "constraint_residual": h,
                "inner_success": bool(inner.success),
            }
        )
        if converged:
            break

    delta_v = np.zeros(case["C"].shape[1])
    delta_v[case["active"]] = dv_scale * y
    pc = compute_pc(case["mu0"] + case["C"] @ delta_v, covariance, case["radius"])
    return {
        "delta_v": delta_v,
        "pc": pc,
        "energy": float(delta_v @ delta_v),
        "total_dv": np.linalg.norm(delta_v.reshape(-1, 3), axis=1).sum(),
        "converged": bool(converged),
        "feasible": bool(pc <= pc_max),
        "history": history,
    }
