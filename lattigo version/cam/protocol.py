"""Manuscript Protocol 1: public preparation, local owner harness, and diagnostics.

Only Go's Server.Evaluate is the untrusted-server computation. Python is the
trusted simulation driver and can inspect synthetic private truth for plots.
"""

from dataclasses import dataclass, asdict
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import time
import numpy as np
from numpy.polynomial import Chebyshev
from scipy.special import logsumexp
from cam.al import private_covariance, solve_al
from cam.orbit import compute_pc


@dataclass(frozen=True)
class ProtocolConfig:
    """Public numerical settings for the local Protocol 1 experiment."""

    samples: int = 1024
    seed: int = 2027
    temperature: float = 2e-4  # (m/s)^2
    eta: float = 100.0
    proposal_std: float = 1e-3  # m/s: Sigma_ws=I in y=dv/(1 mm/s)
    dv_scale: float = 1e-3
    covariance_scale: float = 0.83
    covariance_angle_deg: float = 25.0
    pc_max: float = 1e-4
    determinant_domain: tuple = (0.1, 3.0)
    determinant_degree: int = 63
    weight_domain: tuple = (-80.0, 12.0)
    weight_degree: int = 63
    denominator_domain: tuple = (0.01, 1.25)
    denominator_degree: int = 127
    ckks_error_tolerance: float = 1e-8
    scale_bits: int = 50
    ckks_profile: str = "128bit"
    proposal_mode: str = "full"
    normalize_public_cost: bool = False

    def __post_init__(self):
        if self.ckks_profile not in ("128bit", "verification"):
            raise ValueError("ckks_profile must be '128bit' or 'verification'")

    @property
    def log_n(self):
        return 16 if self.ckks_profile == "128bit" else 11


@lru_cache(maxsize=64)
def make_polynomials(config):
    """Cache deterministic coefficients/validation grids; callers treat them as read-only."""
    functions = {
        "inv_det": (
            lambda x: 1 / x,
            config.determinant_domain,
            config.determinant_degree,
        ),
        "log_det": (np.log, config.determinant_domain, config.determinant_degree),
        "weight": (
            lambda x: np.exp(-config.eta / 2 * np.maximum(x, 0)),
            config.weight_domain,
            config.weight_degree,
        ),
        "inv_den": (
            lambda x: 1 / x,
            config.denominator_domain,
            config.denominator_degree,
        ),
    }
    result = {}
    for name, (function, domain, degree) in functions.items():
        poly = Chebyshev.interpolate(function, degree, domain=domain)
        grid = np.linspace(*domain, 20001)
        result[name] = {
            "domain": list(domain),
            "coefficients": poly.coef.tolist(),
            "degree": degree,
            "grid_max_abs_error": float(np.max(abs(poly(grid) - function(grid)))),
        }
    return result


def polynomial_value(spec, x):
    """Evaluate the declared Chebyshev series on its physical interval."""
    return Chebyshev(spec["coefficients"], domain=spec["domain"])(x)


class ProtocolDomainError(ValueError):
    """An offline circuit input lies outside its declared approximation domain."""


def require_domain(name, values, domain):
    """Reject nonfinite or out-of-domain inputs before encrypted evaluation."""
    values = np.asarray(values)
    if (
        not np.all(np.isfinite(values))
        or values.min() < domain[0]
        or values.max() > domain[1]
    ):
        raise ProtocolDomainError(
            f"{name}: values [{values.min():.8g}, {values.max():.8g}] "
            f"outside agreed Chebyshev domain {domain}; no clipping or extrapolation"
        )


def public_warm_start(case, config):
    """Reuse a warm start only when all public optimization inputs match.

    The digest deliberately excludes private covariance. This prevents stale
    cached maneuvers when thresholds, scaling, geometry or public covariance change.
    """
    digest = hashlib.sha256()
    for key in ("public", "C", "mu0", "active"):
        value = np.ascontiguousarray(case[key])
        digest.update(str((value.shape, value.dtype.str)).encode())
        digest.update(value.tobytes())
    digest.update(repr((case["radius"], config.pc_max, config.dv_scale)).encode())
    signature = digest.hexdigest()
    if case.get("public_warm_signature") != signature:
        case["public_warm"] = solve_al(
            case,
            case["public"],
            pc_max=config.pc_max,
            dv_scale=config.dv_scale,
            penalty=1,
            max_outer=1,
        )
        case["public_warm_signature"] = signature
    return case["public_warm"]


def prepare_protocol_case(case, config, polynomials):
    """Protocol lines 2--7 use PUBLIC data only. One complete AL outer iteration."""
    if not isinstance(config.samples, int) or config.samples < 1:
        raise ValueError("K must be a positive integer")
    if (
        min(
            config.temperature,
            config.proposal_std,
            config.dv_scale,
            config.pc_max,
            config.eta,
        )
        <= 0
    ):
        raise ValueError(
            "Temperature, proposal scale, coordinate scale, Pc limit and eta must be positive"
        )
    warm = public_warm_start(case, config)
    rng = np.random.default_rng(
        config.seed + int(case.get("sample_seed_id", case["id"]))
    )
    active = case["active"]
    if config.proposal_mode == "encounter_subspace":
        # The public row space preserves C v and removes cost-only null directions.
        # This is an explicit change of the Gaussian reference measure in Eq. (15).
        _, singular, vt = np.linalg.svd(case["C"][:, active], full_matrices=False)
        rank = int(np.sum(singular > singular[0] * 1e-12))
        basis = vt[:rank].T
        coordinates = warm["delta_v"][active] @ basis
        draws = coordinates + config.proposal_std * rng.standard_normal(
            (config.samples, rank)
        )
        samples = np.zeros((config.samples, case["C"].shape[1]))
        samples[:, active] = draws @ basis.T
    elif config.proposal_mode == "full":
        samples = np.tile(warm["delta_v"], (config.samples, 1))
        samples[:, active] += config.proposal_std * rng.standard_normal(
            (config.samples, int(active.sum()))
        )
    else:
        raise ValueError(f"Unknown public proposal mode: {config.proposal_mode}")
    # Public normalization: c=sqrt(det(Sigma_public)), units m^2.
    # S=Sigma/c, m=mu/sqrt(c). det(S)=det(Sigma)/c^2; M^2 unchanged.
    scale = float(np.sqrt(np.linalg.det(case["public"])))
    means = (case["mu0"] + samples @ case["C"].T) / np.sqrt(scale)
    log_cost = -np.sum(samples * samples, axis=1) / config.temperature
    # A common PUBLIC factor cancels in the exact weighted ratio, and avoids
    # underflow. It changes the reciprocal's input scale, not the soft estimator.
    cost = (
        np.exp(log_cost - logsumexp(log_cost))
        if config.normalize_public_cost
        else np.exp(log_cost) / config.samples
    )
    threshold = 2 * np.log(case["radius"] ** 2 / (2 * config.pc_max * scale))
    public = {
        "id": case["id"],
        "mu": means.tolist(),
        "samples": (samples / config.dv_scale).tolist(),
        "cost": cost.tolist(),
        "threshold": float(threshold),
        "dv_scale": config.dv_scale,
    }
    if config.proposal_mode == "encounter_subspace":
        # Exact public factorization: sample matrix Phi = B Z, not a new proposal.
        full_basis = np.zeros((samples.shape[1], rank))
        full_basis[active] = basis
        public["sample_basis"] = full_basis.tolist()
        public["sample_coordinates"] = (draws / config.dv_scale).tolist()
    for name, spec in polynomials.items():
        public[name] = {key: spec[key] for key in ("domain", "coefficients")}
    # Local operator inputs: transform each owner's projected covariance separately.
    # Study scenarios keep operator-owned private truth fixed as public data vary.
    if "private_parts" in case:
        parts = [s / scale for s in case["private_parts"]]
    else:
        parts = [
            private_covariance(s, config.covariance_scale, config.covariance_angle_deg)
            / scale
            for s in case["public_parts"]
        ]
    parts = [(s + s.T) / 2 for s in parts]
    return {"public": public, "private_parts": [s.tolist() for s in parts]}, {
        "samples": samples,
        "means": means,
        "scale": scale,
        "log_cost": log_cost,
        "warm": warm,
    }


def plaintext_diagnostics(local, prepared, config):
    """Trusted, offline validation, never sent to or used as a server shortcut.

    Domain checks disclose no intermediate ciphertexts. They cannot certify a
    real private deployment without an agreed input-bound protocol.
    """
    p = local["public"]
    s = np.sum(local["private_parts"], axis=0)
    det = float(np.linalg.det(s))
    require_domain("normalized determinant", [det], p["inv_det"]["domain"])
    require_domain("normalized log determinant", [det], p["log_det"]["domain"])
    inv = polynomial_value(p["inv_det"], det) * np.array(
        [[s[1, 1], -s[0, 1]], [-s[1, 0], s[0, 0]]]
    )
    mu = prepared["means"]
    margin = (
        p["threshold"]
        - polynomial_value(p["log_det"], det)
        - np.einsum("ni,ij,nj->n", mu, inv, mu)
    )
    require_domain("soft-weight argument", margin, p["weight"]["domain"])
    w = polynomial_value(p["weight"], margin)
    weighted = w * np.asarray(p["cost"])
    denominator = float(weighted.sum())
    require_domain("mean denominator", [denominator], p["inv_den"]["domain"])
    polynomial_dv = (prepared["samples"].T @ weighted) * polynomial_value(
        p["inv_den"], denominator
    )
    # Exact soft estimator, same public samples; isolates polynomial error.
    exact_margin = (
        p["threshold"]
        - np.log(det)
        - np.einsum("ni,ij,nj->n", mu, np.linalg.inv(s), mu)
    )
    log_weights = prepared["log_cost"] - config.eta / 2 * np.maximum(exact_margin, 0)
    normalized = np.exp(log_weights - logsumexp(log_weights))
    exact_dv = prepared["samples"].T @ normalized
    return {
        "polynomial_delta_v": polynomial_dv,
        "exact_soft_delta_v": exact_dv,
        "determinant": det,
        "margin_min": float(margin.min()),
        "margin_max": float(margin.max()),
        "denominator": denominator,
        "weight_min": float(w.min()),
        "weight_max": float(w.max()),
        "negative_weights": int(np.sum(w < 0)),
        "exact_soft_ess": float(1 / (normalized @ normalized)),
        "reciprocal_relative_error": float(
            abs(denominator * polynomial_value(p["inv_den"], denominator) - 1)
        ),
    }


def build_backend(folder):
    """Build the local Go executable when its sources have changed."""
    folder = Path(folder).resolve()
    if shutil.which("go") is None:
        raise RuntimeError("Go >=1.24 is required; install it and run this cell again")
    cache = folder / ".cache"
    cache.mkdir(exist_ok=True)
    executable = cache / ("enccam.exe" if os.name == "nt" else "enccam")
    sources = list(folder.glob("*.go")) + [folder / "go.mod", folder / "go.sum"]
    if not executable.exists() or any(
        f.stat().st_mtime > executable.stat().st_mtime for f in sources
    ):
        env = os.environ.copy()
        env["GOCACHE"] = str(cache / "go-build")
        env["GOFLAGS"] = "-p=2"
        subprocess.run(
            ["go", "build", "-buildvcs=false", "-o", str(executable), "."],
            cwd=folder,
            env=env,
            check=True,
        )
    return executable


def run_encrypted(
    cases, config, folder, *, allow_rejections=False, warmup=False, repetitions=1
):
    """Run CKKS and compare final outputs with the trusted reference circuit.

    A diagnostic sweep can record domain rejections per case. It never evaluates
    or repairs rejected cases, and default callers retain fail-fast behavior.
    """
    if not isinstance(repetitions, int) or not 1 <= repetitions <= 1000:
        raise ValueError("repetitions must be an integer between 1 and 1000")
    polynomials = make_polynomials(config)
    local_cases, prepared, diagnostics, failures = [], {}, {}, {}
    accepted = []
    for case in cases:
        local, prep = prepare_protocol_case(case, config, polynomials)
        try:
            diagnostics[case["id"]] = plaintext_diagnostics(local, prep, config)
        except ProtocolDomainError as error:
            if not allow_rejections:
                raise
            failures[case["id"]] = str(error)
            continue
        accepted.append(case)
        local_cases.append(local)
        prepared[case["id"]] = prep
    if not accepted:
        return {
            "results": {},
            "diagnostics": {},
            "prepared": {},
            "failures": failures,
            "polynomials": polynomials,
            "config": asdict(config),
            "setup_seconds": None,
            "parameters": None,
            "process_seconds": None,
        }
    executable = build_backend(folder)
    started = time.perf_counter()
    # This pipe is a LOCAL simulation boundary, not an untrusted-server API.
    # No plaintext private-input file is written to disk.
    env = os.environ.copy()
    # Bound the Go heap target for the larger ring; callers may override it.
    env.setdefault("GOMEMLIMIT", "8GiB")
    completed = subprocess.run(
        [str(executable), "protocol"],
        input=json.dumps(
            {
                "cases": local_cases,
                "scale_bits": config.scale_bits,
                "ckks_profile": config.ckks_profile,
                "warmup": warmup,
                "repetitions": repetitions,
            }
        ),
        text=True,
        capture_output=True,
        cwd=folder,
        timeout=21600,
        env=env,
    )
    if completed.returncode:
        raise RuntimeError(f"CKKS protocol failed:\n{completed.stderr}")
    response = json.loads(completed.stdout)
    by_id = {case["id"]: case for case in accepted}
    for row in response["results"]:
        case = by_id[row["id"]]
        raw = np.array(row["delta_v"])
        if not np.all(np.isfinite(raw)):
            raise RuntimeError(f"Nonfinite CKKS output for {case['id']}")
        row["disabled_output_max_m_s"] = float(
            np.max(abs(raw[~case["active"]]), initial=0)
        )
        # Public permission mask: never apply decoding noise as a forbidden burn.
        raw[~case["active"]] = 0
        row["delta_v"] = raw
        row["ckks_max_error_m_s"] = float(
            np.max(abs(raw - diagnostics[case["id"]]["polynomial_delta_v"]))
        )
        row["precision_passed"] = (
            row["ckks_max_error_m_s"] <= config.ckks_error_tolerance
        )

    results = {row["id"]: row for row in response["results"] if row["repeat"] == 0}
    return {
        **({"repeated_results": response["results"]} if repetitions > 1 else {}),
        "results": results,
        "failures": failures,
        "diagnostics": diagnostics,
        "prepared": prepared,
        "polynomials": polynomials,
        "config": asdict(config),
        "setup_seconds": response["setup_seconds"],
        "parameters": response["parameters"],
        "process_seconds": time.perf_counter() - started,
    }
