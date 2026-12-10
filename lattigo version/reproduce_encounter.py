"""Regenerate the retained encounter-plane figure from saved maneuvers."""

import json
from cam.paths import ROOT
from cam.al import prepare_cases
from cam.scenarios import experiment_cases
from cam.encounter import analyze_encounters, plot_encounter_planes


def main():
    """Reproduce CDM 01 / P1--P4 without rerunning encrypted optimization."""
    cases = experiment_cases(
        prepare_cases(ROOT / "cdm", maneuverable={"11": (False, True)})[0]
    )
    study = json.loads((ROOT / "results/study.json").read_text())
    report = analyze_encounters(cases, study, ROOT)
    plot_encounter_planes(cases, study, report, ROOT, cdm_id="01")


if __name__ == "__main__":
    main()
