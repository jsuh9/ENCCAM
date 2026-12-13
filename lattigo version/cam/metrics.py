"""Fuel proxy, exact disk risk, and estimator summary tables."""

import numpy as np
from cam.config import BASE, METHODS
from cam.orbit import compute_pc


def maneuver_metrics(case, dv, config):
    """Evaluate the returned maneuver with the same fixed private disk integral."""
    mu = case["mu0"] + case["C"] @ dv
    covariance = case["private"]
    pc = compute_pc(mu, covariance, case["radius"])
    constant_pc = (
        case["radius"] ** 2
        / (2 * np.sqrt(np.linalg.det(covariance)))
        * np.exp(-0.5 * mu @ np.linalg.solve(covariance, mu))
    )
    return {
        "pc_private": float(pc),
        "pc_constant_density": float(constant_pc),
        "feasible": bool(pc <= config.pc_max),
        "risk_ratio": float(pc / config.pc_max),
        "total_dv_mm_s": float(1000 * np.linalg.norm(dv.reshape(-1, 3), axis=1).sum()),
        "squared_dv": float(dv @ dv),
    }


def summarize(study):
    """Summarize feasibility and numerical error without discarding failures."""
    result = []
    for setting in study["settings"]:
        for method in METHODS if setting == "baseline" else ("Encrypted",):
            rows = [
                r
                for r in study["rows"]
                if r["setting"] == setting and r["method"] == method
            ]
            valid = [r for r in rows if r.get("status", "completed") == "completed"]
            complete = len(valid) == len(rows) and bool(rows)
            result.append(
                dict(
                    setting=setting,
                    method=method,
                    cases=len(rows),
                    completed=len(valid),
                    rejected=len(rows) - len(valid),
                    feasible=sum(r["pc_nonlinear_tca"] <= BASE.pc_max for r in valid),
                    median_seconds=(
                        float(np.median([r["seconds"] for r in valid]))
                        if complete
                        else float("nan")
                    ),
                    mean_dv_mm_s=(
                        float(np.mean([r["total_dv_mm_s"] for r in valid]))
                        if complete
                        else float("nan")
                    ),
                    worst_pc=(
                        max(r["pc_nonlinear_tca"] for r in valid)
                        if complete
                        else float("nan")
                    ),
                )
            )
    return result


def summarize_estimators(cases, study):
    """Separate statistical, polynomial and CKKS gaps on identical baseline samples."""
    from cam.orbit import compute_pc

    lookup = {
        (r["case"], r["method"]): r for r in study["rows"] if r["setting"] == "baseline"
    }
    rows = []
    for method in ("Private AL", "Exact soft", "Polynomial", "Encrypted"):
        dvs, risks = [], []
        for c in cases:
            diagnostic = study["runs"]["baseline"]["diagnostics"][c["id"]]
            if method in ("Exact soft", "Polynomial"):
                key = (
                    "exact_soft_delta_v"
                    if method == "Exact soft"
                    else "polynomial_delta_v"
                )
                dv = np.asarray(diagnostic[key])
            else:
                dv = np.asarray(lookup[c["id"], method]["delta_v"])
            dvs.append(1000 * np.linalg.norm(dv.reshape(-1, 3), axis=1).sum())
            risks.append(compute_pc(c["mu0"] + c["C"] @ dv, c["private"], c["radius"]))
        rows.append(
            dict(
                method=method,
                mean_dv_mm_s=float(np.mean(dvs)),
                worst_pc=float(max(risks)),
            )
        )
    return rows
