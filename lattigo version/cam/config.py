"""Fixed paper experiment settings; no data-dependent tuning."""

from dataclasses import replace
from cam.protocol import ProtocolConfig

METHODS = ("Public AL", "Private AL", "Encrypted", "No maneuver")


COLORS = ("#d97706", "#059669", "#2563eb", "#94a3b8")


BASE = ProtocolConfig(
    samples=1000,
    temperature=3.5e-6,
    eta=6.0,
    proposal_mode="encounter_subspace",
    normalize_public_cost=True,
    weight_domain=(-80.0, 10.0),
    denominator_domain=(0.005, 0.75),
)


SWEEPS = {
    "degree": (3, 15, 31, 63, 127, 255),
    "samples": (25, 50, 75, *range(100, 1001, 100)),
    "eta": tuple(range(1, 11)),
}


ABLATION_CASE = "P1/04"


ABLATION_BASE = replace(BASE, temperature=1e-4)


def ablation_settings():
    """One fixed encounter and baseline; vary exactly one field per sweep point."""
    result = {"ablation_baseline": ABLATION_BASE}
    for name, values in SWEEPS.items():
        field = "weight_degree" if name == "degree" else name
        for value in values:
            if value != getattr(ABLATION_BASE, field):
                result[f"{name}={value}"] = replace(ABLATION_BASE, **{field: value})
    return result


def settings():
    """Keep the 24-case comparison separate from the single-case ablation."""
    return {"baseline": BASE, **ablation_settings()}


PUBLIC_SCENARIOS = {
    "P1": (0.55, -35.0),
    "P2": (0.70, 60.0),
    "P3": (1.60, -45.0),
    "P4": (2.00, 65.0),
}
