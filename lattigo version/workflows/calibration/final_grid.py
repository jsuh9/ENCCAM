"""Reproduce the final trusted plaintext grid; never select or repair a maneuver.

Run from the project root: python -m workflows.calibration.final_grid
The exploratory scripts beside this file retain the earlier, wider searches.
"""

from dataclasses import replace
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from cam.al import prepare_cases
from cam.protocol import make_polynomials, plaintext_diagnostics, prepare_protocol_case
from cam.orbit import compute_pc
from cam.config import BASE
from cam.scenarios import experiment_cases


def main():
    """Keep all grid outcomes, including invalid polynomial domains and risk failures."""
    raw, _, _ = prepare_cases(ROOT / "cdm", maneuverable={"11": (False, True)})
    cases = experiment_cases(raw)
    rows = []
    for temperature in (2e-6, 2.5e-6, 3e-6, 3.5e-6, 4e-6):
        for eta in (4.0, 6.0, 8.0, 10.0, 12.0):
            config = replace(BASE, samples=1024, temperature=temperature, eta=eta)
            risks, fuel, denominators, failed = [], [], [], []
            for case in cases:
                local, prepared = prepare_protocol_case(
                    case, config, make_polynomials(config)
                )
                try:
                    diagnostic = plaintext_diagnostics(local, prepared, config)
                except ValueError:
                    failed.append(case["id"])
                    continue
                dv = diagnostic["polynomial_delta_v"]
                risks.append(
                    compute_pc(
                        case["mu0"] + case["C"] @ dv,
                        case["private"],
                        case["radius"],
                    )
                )
                fuel.append(1000 * np.linalg.norm(dv.reshape(-1, 3), axis=1).sum())
                denominators.append(diagnostic["denominator"])
            rows.append(
                dict(
                    tau=temperature,
                    eta=eta,
                    mean_dv=float(np.mean(fuel)),
                    passes=sum(r <= config.pc_max for r in risks),
                    max_pc=float(max(risks)),
                    min_den=float(min(denominators)),
                    fail=failed,
                )
            )
    (ROOT / "results/calibration/final_calibration.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
