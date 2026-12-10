"""Trusted fixed-grid calibration; never selects a maneuver or hides cases."""

from pathlib import Path
import sys, json

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import os

os.chdir(ROOT)
from dataclasses import replace
import numpy as np
from scipy.special import logsumexp
from numpy.polynomial import Chebyshev
from cam.al import prepare_cases
from cam.scenarios import experiment_cases
from cam.protocol import ProtocolConfig, public_warm_start
from cam.orbit import compute_pc

raw, _, _ = prepare_cases("cdm", maneuverable={"11": (False, True)})
cases = experiment_cases(raw)
saved = []
for factor in [0.3, 0.5, 0.7]:
    std = 1e-3
    data = []
    for c in cases:
        warm = public_warm_start(c, ProtocolConfig())["delta_v"]
        active = c["active"]
        _, _, vt = np.linalg.svd(c["C"][:, active], full_matrices=False)
        b = vt.T
        rng = np.random.default_rng(2027 + c["sample_seed_id"])
        samples = np.zeros((1024, len(warm)))
        samples[:, active] = (b @ (b.T @ warm[active])) + std * rng.standard_normal(
            (1024, 2)
        ) @ b.T
        mu = c["mu0"] + samples @ c["C"].T
        cov = c["private"]
        x = 2 * np.log(
            c["radius"] ** 2 / (2e-4 * factor * np.sqrt(np.linalg.det(cov)))
        ) - np.einsum("ni,ij,nj->n", mu, np.linalg.inv(cov), mu)
        data.append((c, samples, x, np.sum(samples * samples, axis=1)))
    lower = min(d[2].min() for d in data)
    upper = max(d[2].max() for d in data)
    print("STD DOMAIN", std, lower, upper, flush=True)
    domain = (-100.0, 16.0)
    for tau in [1e-6, 1.5e-6, 2e-6, 3e-6]:
        for eta in [1.0, 2.0, 3.0, 4.0]:
            for degree in [31, 63, 127]:
                poly = Chebyshev.interpolate(
                    lambda x: np.exp(-eta / 2 * np.maximum(x, 0)), degree, domain=domain
                )
                dvs = []
                pcs = []
                dens = []
                for c, samples, x, energy in data:
                    cost = np.exp(-energy / tau - logsumexp(-energy / tau))
                    w = cost * poly(x)
                    den = w.sum()
                    dv = samples.T @ w / den
                    dvs.append(1000 * np.linalg.norm(dv.reshape(-1, 3), axis=1).sum())
                    pcs.append(
                        compute_pc(c["mu0"] + c["C"] @ dv, c["private"], c["radius"])
                    )
                    dens.append(den)
                row = dict(
                    design_risk_factor=factor,
                    std=std,
                    tau=tau,
                    eta=eta,
                    degree=degree,
                    domain=domain,
                    mean_dv=float(np.mean(dvs)),
                    pass_count=sum(v <= 1e-4 for v in pcs),
                    max_pc=float(max(pcs)),
                    min_den=float(min(dens)),
                    max_den=float(max(dens)),
                )
                saved.append(row)
    best = sorted(
        [
            r
            for r in saved
            if r["min_den"] > 0.001 and r["pass_count"] == 24 and r["degree"] == 63
        ],
        key=lambda r: r["mean_dv"],
    )[:8]
    print("BEST", best, flush=True)
Path(".cache/subspace_calibration_margin.json").write_text(json.dumps(saved, indent=2))
