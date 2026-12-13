"""Four-method experiment orchestration and resumable result checkpoints."""

from dataclasses import asdict
from pathlib import Path
import csv, json, time
import numpy as np
from cam.al import solve_al
from cam.protocol import run_encrypted
from cam.validation import nonlinear_check
from cam.metrics import maneuver_metrics
from cam.config import BASE, METHODS, ABLATION_CASE, settings
from cam.artifacts import _json_default, source_fingerprint


def solve_baselines(cases):
    """Solve public and oracle-private AL; reuse identical private designs across scenarios."""
    solutions, private = {}, {}
    for c in cases:
        solutions[c["id"]] = {}
        for method, covariance in [
            ("Public AL", c["public"]),
            ("Private AL", c["private"]),
        ]:
            if method == "Private AL" and c["cdm_id"] in private:
                solutions[c["id"]][method] = private[c["cdm_id"]]
                continue
            start = time.perf_counter()
            sol = solve_al(c, covariance, pc_max=BASE.pc_max, dv_scale=BASE.dv_scale)
            sol["seconds"] = time.perf_counter() - start
            solutions[c["id"]][method] = sol
            if method == "Private AL":
                private[c["cdm_id"]] = sol
    return solutions


def _row(c, setting, method, dv, seconds, config, **extra):
    """Report every design under the same private truth, including violations."""
    metrics = maneuver_metrics(c, np.asarray(dv), config)
    check = nonlinear_check(c, np.asarray(dv), c["maneuver_times"], config.pc_max)
    return dict(
        case=c["id"],
        scenario=c["scenario"],
        cdm=c["cdm_id"],
        setting=setting,
        method=method,
        seconds=seconds,
        status="completed",
        delta_v=np.asarray(dv).tolist(),
        **metrics,
        **check,
        **extra,
    )


def run_experiment(cases, baselines, folder, *, ckks_profile=BASE.ckks_profile):
    """Checkpoint real encrypted outputs; restart only from a matching numerical source fingerprint."""
    folder = Path(folder)
    output = folder / "results"
    output.mkdir(exist_ok=True)
    config = settings(ckks_profile)
    serialized_config = {k: asdict(v) for k, v in config.items()}
    digest = source_fingerprint(folder, serialized_config)
    path = output / "profiles" / ckks_profile / "study.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    study = dict(
        source_sha256=digest,
        settings=serialized_config,
        rows=[],
        runs={},
    )
    if path.exists():
        saved = json.loads(path.read_text())
        if saved.get("source_sha256") == digest:
            study = saved
    if not study["rows"]:
        for c in cases:
            for method in METHODS[:2]:
                sol = baselines[c["id"]][method]
                study["rows"].append(
                    _row(
                        c,
                        "baseline",
                        method,
                        sol["delta_v"],
                        sol["seconds"],
                        BASE,
                        converged=bool(sol["converged"]),
                    )
                )
            study["rows"].append(
                _row(c, "baseline", "No maneuver", np.zeros(c["C"].shape[1]), 0.0, BASE)
            )
    for name, cfg in config.items():
        if name in study["runs"]:
            continue
        print(
            f"{name}: {len(cases) if name == 'baseline' else 1} cases, "
            f"profile={cfg.ckks_profile}, N={1 << cfg.log_n}, scale=2^{cfg.scale_bits}",
            flush=True,
        )
        selected = (
            cases
            if name == "baseline"
            else [c for c in cases if c["id"] == ABLATION_CASE]
        )
        run = run_encrypted(selected, cfg, folder, allow_rejections=True)
        if name == "baseline" and run["failures"]:
            raise ValueError(f"Baseline preflight failed: {run['failures']}")
        study["runs"][name] = {k: v for k, v in run.items() if k != "prepared"}
        for c in selected:
            if c["id"] in run["failures"]:
                # A rejected normalization is not a zero-cost or feasible maneuver.
                study["rows"].append(
                    dict(
                        case=c["id"],
                        scenario=c["scenario"],
                        cdm=c["cdm_id"],
                        setting=name,
                        method="Encrypted",
                        status="preflight_rejected",
                        rejection_reason=run["failures"][c["id"]],
                        seconds=None,
                        total_dv_mm_s=None,
                        pc_nonlinear_tca=None,
                        delta_v=None,
                        precision_passed=False,
                    )
                )
                continue
            r = run["results"][c["id"]]
            study["rows"].append(
                _row(
                    c,
                    name,
                    "Encrypted",
                    r["delta_v"],
                    r["seconds"] + r["encrypt_seconds"] + r["finalize_seconds"],
                    cfg,
                    precision_passed=r["precision_passed"],
                    ckks_error_m_s=r["ckks_max_error_m_s"],
                )
            )
        pending = path.with_suffix(".tmp")
        pending.write_text(
            json.dumps(study, indent=2, default=_json_default), encoding="utf-8"
        )
        pending.replace(path)
    # Keep the standard export entry point in sync with the selected profile.
    pending = output / "study.tmp"
    pending.write_text(json.dumps(study, indent=2, default=_json_default), encoding="utf-8")
    pending.replace(output / "study.json")
    return study
