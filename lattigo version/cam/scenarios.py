"""Public covariance scenarios and fixed operator-owned private truth."""

from cam.al import private_covariance
from cam.config import PUBLIC_SCENARIOS


def make_scenarios(base_cases):
    """Apply public scale/rotation to the original CDM, preserving private truth."""
    scenarios = {}
    for name, (scale, angle) in PUBLIC_SCENARIOS.items():
        scenarios[name] = []
        for original in base_cases:
            private_parts = [
                private_covariance(s, 0.83, 25.0) for s in original["public_parts"]
            ]
            public_parts = [
                private_covariance(s, scale, angle) for s in original["public_parts"]
            ]
            scenarios[name].append(
                {
                    **original,
                    "scenario": name,
                    "public_parts": public_parts,
                    "public": sum(public_parts),
                    "private_parts": private_parts,
                    "private": sum(private_parts),
                }
            )
    return scenarios


def experiment_cases(cases):
    """Label each scenario/CDM uniquely while preserving paired public RNG seeds."""
    return [
        dict(c, id=f"{scenario}/{c['id']}", cdm_id=c["id"], sample_seed_id=int(c["id"]))
        for scenario, group in make_scenarios(cases).items()
        for c in group
    ]
