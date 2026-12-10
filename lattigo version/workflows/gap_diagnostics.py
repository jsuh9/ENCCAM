"""Offline estimator-gap diagnostics; never used to repair encrypted maneuvers.

The extra pilot settings retain the original temperature/eta study. They are
separate from the moderated subspace baseline now validated in main.ipynb.
"""

from pathlib import Path
import json

import numpy as np
from scipy.special import logsumexp

from cam.al import prepare_cases
from cam.protocol import ProtocolConfig, public_warm_start
from cam.orbit import compute_pc
from cam.scenarios import experiment_cases


def metrics(case, dv):
    """Evaluate both the manuscript objective and the reported fuel proxy."""
    mean = case["mu0"] + case["C"] @ dv
    return {
        "total_dv_mm_s": float(1000 * np.linalg.norm(dv.reshape(-1, 3), axis=1).sum()),
        "squared_dv": float(dv @ dv),
        "pc_private": float(compute_pc(mean, case["private"], case["radius"])),
    }


def pilot(case, count, temperature, subspace=False):
    """Use public-only proposals, then evaluate exact-soft weights in trusted plaintext."""
    config = ProtocolConfig()
    warm = public_warm_start(case, config)["delta_v"]
    active = case["active"]
    rng = np.random.default_rng(config.seed + int(case["sample_seed_id"]))
    if subspace:
        _, singular, vt = np.linalg.svd(case["C"][:, active], full_matrices=False)
        rank = int(np.sum(singular > singular[0] * 1e-12))
        basis = vt[:rank].T
        center = basis @ (basis.T @ warm[active])
        proposals = (
            center + config.proposal_std * rng.standard_normal((count, rank)) @ basis.T
        )
    else:
        proposals = warm[active] + config.proposal_std * rng.standard_normal(
            (count, int(active.sum()))
        )
    means = case["mu0"] + proposals @ case["C"][:, active].T
    cov = case["private"]
    margin = 2 * np.log(
        case["radius"] ** 2 / (2 * config.pc_max * np.sqrt(np.linalg.det(cov)))
    )
    margin -= np.einsum("ni,ij,nj->n", means, np.linalg.inv(cov), means)
    log_weights = -np.sum(
        proposals**2, axis=1
    ) / temperature - config.eta / 2 * np.maximum(margin, 0)
    weights = np.exp(log_weights - logsumexp(log_weights))
    dv = np.zeros_like(warm)
    dv[active] = proposals.T @ weights
    return dict(**metrics(case, dv), effective_samples=float(1 / (weights @ weights)))


def run(folder, verbose=True):
    """Record a fixed, unfiltered comparison across all four scenarios and six CDMs."""
    folder = Path(folder)
    study = json.loads((folder / "results/study.json").read_text())
    raw, _, _ = prepare_cases(folder / "cdm", maneuverable={"11": (False, True)})
    cases = experiment_cases(raw)
    rows = []
    for case in cases:
        diagnostics = study["runs"]["baseline"]["diagnostics"][case["id"]]
        for method in ("Private AL", "Encrypted", "Exact soft", "Plain polynomial"):
            if method in ("Private AL", "Encrypted"):
                entry = next(
                    r
                    for r in study["rows"]
                    if r["case"] == case["id"]
                    and r["method"] == method
                    and r["setting"] == "baseline"
                )
                dv = np.asarray(entry["delta_v"])
            else:
                dv = np.asarray(
                    diagnostics[
                        (
                            "exact_soft_delta_v"
                            if method == "Exact soft"
                            else "polynomial_delta_v"
                        )
                    ]
                )
            rows.append(dict(case=case["id"], method=method, **metrics(case, dv)))
        for name, count, temperature, subspace in [
            ("Full proposal, K=8192", 8192, 2e-4, False),
            ("Full proposal, colder", 8192, 2e-6, False),
            ("Public subspace, original temperature", 8192, 2e-4, True),
            ("Public subspace, colder", 8192, 2e-6, True),
            ("Public subspace, coldest", 8192, 2e-7, True),
        ]:
            rows.append(
                dict(
                    case=case["id"],
                    method=name,
                    **pilot(case, count, temperature, subspace)
                )
            )
    summary = []
    for name in dict.fromkeys(r["method"] for r in rows):
        group = [r for r in rows if r["method"] == name]
        summary.append(
            dict(
                method=name,
                mean_dv_mm_s=float(np.mean([r["total_dv_mm_s"] for r in group])),
                mean_squared_dv=float(np.mean([r["squared_dv"] for r in group])),
                worst_pc=max(r["pc_private"] for r in group),
                strict_feasible=sum(r["pc_private"] <= 1e-4 for r in group),
                mean_effective_samples=(
                    float(np.mean([r.get("effective_samples", np.nan) for r in group]))
                    if "effective_samples" in group[0]
                    else None
                ),
            )
        )
    output = dict(
        baseline_source_sha256=study["source_sha256"],
        baseline_settings=study["settings"]["baseline"],
        pilot_eta=100,
        pilot_proposal_std_m_s=1e-3,
        scope="Trusted plaintext diagnostics; pilot settings are not encrypted or nonlinearly validated",
        rows=rows,
        summary=summary,
    )
    (folder / "results/gap_diagnostics.json").write_text(
        json.dumps(output, indent=2) + "\n"
    )
    if verbose:
        for row in summary:
            print(row, flush=True)
    return output


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[1])
