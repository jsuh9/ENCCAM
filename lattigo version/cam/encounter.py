"""Trusted encounter-plane diagnostics of existing maneuvers; no optimizer changes."""

from pathlib import Path
import csv
import json

import numpy as np
from scipy.optimize import brentq

from cam.orbit import compute_pc
from cam.validation import trajectory_positions


def analyze_encounters(cases, study, folder):
    """Compare linear and independently propagated mean z at fixed nominal TCA."""
    lookup = {
        (r["case"], r["method"]): r for r in study["rows"] if r["setting"] == "baseline"
    }
    rows = []
    for case in cases:
        for method in ("No maneuver", "Public AL", "Private AL", "Encrypted"):
            result = lookup[case["id"], method]
            dv = np.asarray(result["delta_v"])
            positions = trajectory_positions(case, dv, np.array([0.0]))[:, 0]
            z = case["projector"] @ (positions[1] - positions[0])
            linear = case["mu0"] + case["C"] @ dv
            shift = z - case["mu0"]
            rows.append(
                dict(
                    case=case["id"],
                    scenario=case["scenario"],
                    cdm=case["cdm_id"],
                    method=method,
                    z1_m=float(z[0]),
                    z2_m=float(z[1]),
                    z1_linear_m=float(linear[0]),
                    z2_linear_m=float(linear[1]),
                    shift_z1_m=float(shift[0]),
                    shift_z2_m=float(shift[1]),
                    shift_norm_m=float(np.linalg.norm(shift)),
                    mean_miss_distance_m=float(np.linalg.norm(z)),
                    mahalanobis_squared=float(z @ np.linalg.solve(case["private"], z)),
                    linearization_error_m=float(np.linalg.norm(z - linear)),
                    pc_exact=float(compute_pc(z, case["private"], case["radius"])),
                    pc_constant_density=float(
                        case["radius"] ** 2
                        / (2 * np.sqrt(np.linalg.det(case["private"])))
                        * np.exp(-0.5 * z @ np.linalg.solve(case["private"], z))
                    ),
                    total_dv_mm_s=result["total_dv_mm_s"],
                    closest_time_offset_s=result["closest_time_offset_s"],
                )
            )
    output = Path(folder) / "results"
    report = dict(
        scope="Mean of random encounter-plane z, at fixed nominal TCA; fixed private covariance and projector.",
        source_sha256=study["source_sha256"],
        rows=rows,
        max_linearization_error_m=max(r["linearization_error_m"] for r in rows),
        max_shift_m=max(r["shift_norm_m"] for r in rows),
        max_closest_time_offset_s=max(abs(r["closest_time_offset_s"]) for r in rows),
    )
    (output / "encounter_plane.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    with (output / "encounter_plane.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return report


def risk_boundary(case, threshold):
    """Trace the disk-integrated private-risk contour by root solving along rays."""
    eigenvalues, eigenvectors = np.linalg.eigh(case["private"])
    root = eigenvectors @ np.diag(np.sqrt(eigenvalues))
    if compute_pc(np.zeros(2), case["private"], case["radius"]) <= threshold:
        return np.empty((0, 2))
    points = []
    for angle in np.linspace(0, 2 * np.pi, 97):
        direction = root @ np.array([np.cos(angle), np.sin(angle)])

        def residual(radius):
            return (
                compute_pc(radius * direction, case["private"], case["radius"])
                - threshold
            )

        upper = 8.0
        while residual(upper) > 0:
            upper *= 2
        points.append(brentq(residual, 0, upper, xtol=1e-10) * direction)
    return np.asarray(points)


def plot_encounter_planes(cases, study, report, folder, cdm_id="01"):
    """Compare public-covariance scenarios for one CDM on identical plane axes."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle

    cases = [c for c in cases if c["cdm_id"] == cdm_id]
    if not cases:
        raise ValueError(f"Unknown CDM: {cdm_id}")
    # A shared contour is valid only when private truth and the plane are fixed.
    for case in cases[1:]:
        for key in ("private", "projector"):
            if not np.array_equal(case[key], cases[0][key]):
                raise ValueError(f"Cannot share the risk contour: {key} differs")
    cdms = [cdm_id]
    scenarios = list(dict.fromkeys(c["scenario"] for c in cases))
    lookup = {(r["case"], r["method"]): r for r in report["rows"]}
    contours, limits = {}, {}
    for cdm in cdms:
        group = [c for c in cases if c["cdm_id"] == cdm]
        contour = risk_boundary(group[0], study["settings"]["baseline"]["pc_max"])
        contours[cdm] = contour
        points = np.array(
            [[r["z1_m"], r["z2_m"]] for r in report["rows"] if r["cdm"] == cdm]
        )
        points = np.vstack((points, contour, [[0, 0]]))
        center = (points.max(axis=0) + points.min(axis=0)) / 2
        half = max(np.ptp(points, axis=0)) * 0.57
        limits[cdm] = (center, half)
    styles = [
        ("No maneuver", "#64748b", "x"),
        ("Public AL", "#d97706", "^"),
        ("Private AL", "#059669", "o"),
        ("Encrypted", "#2563eb", "s"),
    ]
    fig, axes = plt.subplots(
        1,
        len(scenarios),
        figsize=(18, 5.8),
        layout="constrained",
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    for case in cases:
        i, j = scenarios.index(case["scenario"]), cdms.index(case["cdm_id"])
        ax = axes[0, i]
        contour = contours[case["cdm_id"]]
        if len(contour):
            ax.fill(*contour.T, color="#e2e8f0", alpha=0.45)
            ax.plot(*contour.T, color="#475569", lw=1)
        ax.add_patch(Circle((0, 0), case["radius"], color="#ef4444", alpha=0.7))
        start = lookup[case["id"], "No maneuver"]
        start = np.array([start["z1_m"], start["z2_m"]])
        for method, color, marker in styles:
            r = lookup[case["id"], method]
            point = np.array([r["z1_m"], r["z2_m"]])
            if method != "No maneuver":
                ax.annotate(
                    "",
                    xy=point,
                    xytext=start,
                    arrowprops=dict(arrowstyle="->", color=color, lw=1, alpha=0.65),
                )
            ax.scatter(*point, color=color, marker=marker, s=42, zorder=4)
        center, half = limits[case["cdm_id"]]
        ax.set(
            xlim=(center[0] - half, center[0] + half),
            ylim=(center[1] - half, center[1] + half),
        )
        ax.set_aspect("equal")
        ax.set_title(case["id"], fontsize=10)
        ax.grid(alpha=0.2)
        ax.tick_params(labelsize=8)
        ax.set_xlabel(r"$\mu_{z,1}$ (m)")
        if i == 0:
            ax.set_ylabel(r"$\mu_{z,2}$ (m)")
    handles = [
        Line2D([], [], color=c, marker=m, ls="", label=name) for name, c, m in styles
    ]
    handles += [
        Line2D(
            [],
            [],
            color="#475569",
            label=r"Exact private $P_c=10^{-4}$ (inside: higher risk)",
        ),
        Line2D([], [], color="#ef4444", lw=6, label="Hard-body disk (20 m)"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=10)
    fig.suptitle(
        f"CDM {cdm_id}: mean encounter-plane position at nominal TCA\n"
        "Same private covariance and risk boundary in all panels; public covariance varies",
        fontsize=14,
    )
    for ext in ("png", "pdf"):
        fig.savefig(
            Path(folder) / "results" / f"plot1_encounter_plane.{ext}",
            dpi=170,
            bbox_inches="tight",
        )
    return fig
