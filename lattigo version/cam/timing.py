"""Checkpoint repeated CKKS timings without mixing them with one-shot design runs."""

from pathlib import Path
from dataclasses import asdict
import json

import numpy as np

from cam.protocol import run_encrypted
from cam.artifacts import _json_default

REPETITIONS = 10
ORDER_SEED = 20271209
PROFILE_KEYS = (
    "log_n",
    "slots",
    "log_q",
    "log_p",
    "log_scale",
    "max_level",
    "error_sigma",
    "key_switch_sigma",
    "secret",
    "parties",
    "bootstrapping",
)


def _write_json(path, value):
    """Replace a small checkpoint atomically, preserving completed encrypted trials."""
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, default=_json_default), encoding="utf-8"
    )
    temporary.replace(path)


def summarize_trials(records, names, case_ids, repetitions=REPETITIONS):
    """Average equally across cases and repeats; SD describes the repeat-wise means."""
    summary = {}
    for name in names:
        selected = [r for r in records if r["setting"] == name]
        if len(selected) != repetitions or {r["repeat"] for r in selected} != set(
            range(repetitions)
        ):
            raise ValueError(f"Incomplete repeated timings: {name}")
        selected.sort(key=lambda r: r["repeat"])
        times = []
        errors = []
        for record in selected:
            if record["failures"] or set(record["results"]) != set(case_ids):
                raise ValueError(f"Incomplete paired case cohort: {name}")
            times.append(
                [
                    sum(
                        record["results"][cid][key]
                        for key in ("seconds", "encrypt_seconds", "finalize_seconds")
                    )
                    for cid in case_ids
                ]
            )
            errors.extend(
                record["results"][cid]["ckks_max_error_m_s"] for cid in case_ids
            )
        times = np.asarray(times)
        repeat_means = times.mean(axis=1)
        summary[name] = dict(
            repeats=repetitions,
            cases=len(case_ids),
            evaluations=times.size,
            mean_seconds=float(repeat_means.mean()),
            sd_repeat_mean_seconds=float(repeat_means.std(ddof=1)),
            repeat_mean_seconds=repeat_means.tolist(),
            case_mean_seconds=dict(zip(case_ids, times.mean(axis=0).tolist())),
            max_ckks_error_m_s=max(errors),
            precision_passed=all(
                r["results"][cid]["precision_passed"]
                for r in selected
                for cid in case_ids
            ),
        )
    return summary


def run_timing_study(cases, study, folder):
    """Time one encounter with repeated fresh encryptions and one excluded warmup.

    Repetitions share setup and public samples. Only the selected parameter
    changes between settings; there is no Cartesian product of the grids.
    """
    from cam.config import ABLATION_CASE, ablation_settings

    folder = Path(folder)
    configs = ablation_settings(study["settings"]["baseline"]["ckks_profile"])
    names = list(configs)
    case = next(c for c in cases if c["id"] == ABLATION_CASE)
    case_ids = [case["id"]]
    digest = study["source_sha256"]
    trial_folder = folder / "results" / "timing_trials" / digest
    trial_folder.mkdir(parents=True, exist_ok=True)
    profile = {
        key: study["runs"]["ablation_baseline"]["parameters"][key]
        for key in PROFILE_KEYS
    }
    metadata = dict(
        source_sha256=digest,
        repetitions=REPETITIONS,
        order_seed=ORDER_SEED,
        cases=case_ids,
        settings={k: asdict(v) for k, v in configs.items()},
        warmup_cases_per_setting=1,
        fixed_public_samples=True,
        key_setup="Once per setting, outside online timings",
        fixed_ckks=profile,
    )
    _write_json(trial_folder / "manifest.json", metadata)
    rejections = {
        r["setting"]: r["rejection_reason"]
        for r in study["rows"]
        if r["case"] == ABLATION_CASE
        and r["method"] == "Encrypted"
        and r["status"] == "preflight_rejected"
    }
    valid_names = [name for name in names if name not in rejections]
    records = []
    order = np.random.default_rng(ORDER_SEED).permutation(len(names))
    for done, index in enumerate(order, 1):
        name = names[index]
        if name in rejections:
            print(f"Timing skipped: {name}: {rejections[name]}", flush=True)
            continue
        path = trial_folder / f"setting_{index:02d}.json"
        if path.exists():
            batch = json.loads(path.read_text(encoding="utf-8"))
            if batch["source_sha256"] != digest or batch["setting"] != name:
                raise ValueError(f"Mismatched timing checkpoint: {path}")
        else:
            run = run_encrypted(
                [case],
                configs[name],
                folder,
                allow_rejections=True,
                warmup=True,
                repetitions=REPETITIONS,
            )
            if run["failures"]:
                raise ValueError(
                    f"Ablation preflight failed: {name}: {run['failures']}"
                )
            if {key: run["parameters"][key] for key in PROFILE_KEYS} != profile:
                raise ValueError("CKKS profile changed during timing sweep")
            batch = dict(
                source_sha256=digest,
                setting=name,
                setup_seconds=run["setup_seconds"],
                process_seconds=run["process_seconds"],
                parameters=run["parameters"],
                records=[
                    dict(
                        setting=name,
                        repeat=row["repeat"],
                        failures={},
                        results={case["id"]: row},
                    )
                    for row in run["repeated_results"]
                ],
            )
            # Check the count before accepting a checkpoint; no warmup output is included.
            summarize_trials(batch["records"], [name], case_ids)
            _write_json(path, batch)
        records.extend(batch["records"])
        print(
            f"Timing {done}/{len(names)}: {name}, {REPETITIONS} repeats of {ABLATION_CASE}",
            flush=True,
        )
    result = {
        **metadata,
        "rejected_settings": rejections,
        "measured_evaluations": len(records),
        "summary": {
            **summarize_trials(records, valid_names, case_ids),
            **{
                name: dict(
                    status="preflight_rejected",
                    rejection_reason=reason,
                    repeats=0,
                    cases=len(case_ids),
                    evaluations=0,
                    mean_seconds=None,
                    sd_repeat_mean_seconds=None,
                )
                for name, reason in rejections.items()
            },
        },
        "trial_directory": str(trial_folder.relative_to(folder)),
        "timing_definition": f"Mean online encryption + evaluation + finalization over {REPETITIONS} repetitions of {ABLATION_CASE}; the table reports their sample standard deviation.",
        "design_metrics": "Fuel and nonlinear risk use the separate fixed-seed design; repeats retain that public sample set and validate final outputs against the same polynomial reference.",
    }
    _write_json(folder / "results/timing_study.json", result)
    return result
