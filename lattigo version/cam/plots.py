"""Publication figures; data transformations and axis choices are explicit."""

from pathlib import Path
import numpy as np
from cam.config import BASE, METHODS, COLORS, SWEEPS, ABLATION_BASE, ABLATION_CASE


def _save(fig, folder, name):
    """Export each figure as vector PDF and raster PNG."""
    for extension in ("pdf", "png"):
        fig.savefig(
            Path(folder) / "results" / f"{name}.{extension}",
            dpi=170,
            bbox_inches="tight",
        )
    return fig


def plot_case_metrics(cases, study, folder):
    """Compare each case with grouped bars, retaining every infeasible maneuver."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(19, 5), layout="constrained")
    lookup = {
        (r["case"], r["method"]): r for r in study["rows"] if r["setting"] == "baseline"
    }
    x = np.arange(len(cases))
    width = 0.21
    for j, (method, color) in enumerate(zip(METHODS, COLORS)):
        rows = [lookup[c["id"], method] for c in cases]
        for ax, key in zip(axes, ("total_dv_mm_s", "pc_nonlinear_tca")):
            ax.bar(
                x + (j - (len(METHODS) - 1) / 2) * width,
                [r[key] for r in rows],
                width,
                color=color,
                label=method,
            )
    axes[0].set_ylabel("Total delta-v (mm/s; fuel proxy)")
    axes[0].set_title("No maneuver: zero delta-v")
    axes[1].set_ylabel("Final collision probability")
    axes[1].set_yscale("log")
    axes[1].axhline(BASE.pc_max, color="black", ls="--", label=r"$P_{c,\max}=10^{-4}$")
    for ax in axes:
        ax.set_xticks(x, [c["id"] for c in cases], rotation=90)
        ax.grid(axis="y", alpha=0.2)
        ax.legend()
    return _save(fig, folder, "plot2_case_metrics")


def plot_ablations(study, folder, timing):
    """Show fuel and final risk in a 2 by 3 grid; timing is reported separately."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    if timing["source_sha256"] != study["source_sha256"]:
        raise ValueError("Timing and design results have different source fingerprints")
    risk_limit = study["settings"]["baseline"]["pc_max"]
    fig = plt.figure(figsize=(14, 8), layout="constrained")
    grid = fig.add_gridspec(3, 3, height_ratios=[1, 1.12, 0.23])
    blue, red = "#2563eb", "#b91c1c"
    titles = ("Weight-polynomial degree", "Number of samples", r"Penalty $\eta$")
    xlabels = ("Degree", "Samples, K", r"$\eta$")
    ylabels = ("Total delta-v (mm/s)", r"Collision risk, $P_c/P_{c,\max}$")
    for col, (name, values) in enumerate(SWEEPS.items()):
        field = "weight_degree" if name == "degree" else name
        groups = []
        for value in values:
            setting = (
                "ablation_baseline"
                if value == getattr(ABLATION_BASE, field)
                else f"{name}={value}"
            )
            rows = [
                r
                for r in study["rows"]
                if r["case"] == ABLATION_CASE
                and r["setting"] == setting
                and r["method"] == "Encrypted"
            ]
            if len(rows) != 1 or rows[0]["status"] not in (
                "completed",
                "preflight_rejected",
            ):
                raise ValueError(f"Incomplete ablation design: {setting}")
            groups.append(rows[0])
        y = np.array(
            [
                [
                    r["total_dv_mm_s"] if r["status"] == "completed" else np.nan
                    for r in groups
                ],
                [
                    (
                        r["pc_nonlinear_tca"] / risk_limit
                        if r["status"] == "completed"
                        else np.nan
                    )
                    for r in groups
                ],
            ]
        )
        # Independent panel limits keep small fuel changes visible and include the risk limit.
        fuel_low, fuel_high = float(np.nanmin(y[0])), float(np.nanmax(y[0]))
        fuel_pad = max(
            (fuel_high - fuel_low) * 0.2, abs(float(np.nanmean(y[0]))) * 0.01, 0.1
        )
        risk_low, risk_high = min(float(np.nanmin(y[1])), 1.0), max(
            float(np.nanmax(y[1])), 1.0
        )
        risk_pad = max((risk_high - risk_low) * 0.18, 0.05)
        limits = [
            (max(0.0, fuel_low - fuel_pad), fuel_high + fuel_pad),
            (max(0.0, risk_low - risk_pad), risk_high + risk_pad),
        ]
        x = np.arange(len(values))
        default = list(values).index(getattr(ABLATION_BASE, field))
        for row in range(2):
            ax = fig.add_subplot(grid[row, col])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            if row == 1:
                ax.axhspan(1, limits[row][1], color="#fff1f2", zorder=0)
                ax.axhline(1, color=red, ls="--", lw=1.2, zorder=2)
            ax.plot(x, y[row], "o-", color=blue, lw=1.8, markersize=5, zorder=4)
            ax.plot(
                default,
                y[row, default],
                marker="D",
                markersize=8,
                mfc="white",
                mec=blue,
                mew=2,
                ls="",
                zorder=5,
            )
            for k, value in enumerate(y[row]):
                if not np.isfinite(value):
                    ax.text(
                        k,
                        0.06,
                        "Rejected",
                        transform=ax.get_xaxis_transform(),
                        ha="center",
                        va="bottom",
                        fontsize=8,
                        color=red,
                        rotation=90,
                    )
                    continue
                if row == 1:
                    label = "Pass" if value <= 1 else "Fail"
                elif len(values) <= 5 or k in (0, len(values) - 1, default):
                    label = f"{value:.1f}"
                else:
                    continue
                ax.annotate(
                    label,
                    (k, value),
                    xytext=(0, 9),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                    color="#1e3a8a",
                    zorder=6,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1),
                )
            ax.set_xlim(-0.45, len(values) - 0.55)
            ax.set_ylim(*limits[row])
            ax.set_xticks(x, [f"{v:g}" for v in values])
            if len(values) > 10:
                ax.tick_params(axis="x", labelrotation=45)
            ax.tick_params(
                labelbottom=row == 1,
                labelleft=True,
                labelsize=9,
                length=3,
                color="#94a3b8",
            )
            ax.grid(axis="y", color="#cbd5e1", alpha=0.5, lw=0.7)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("#cbd5e1")
            if col == 0:
                ax.set_ylabel(ylabels[row], fontsize=11, labelpad=10)
            if row == 0:
                ax.set_title(titles[col], fontsize=12, fontweight="bold", pad=12)
            if row == 1:
                ax.set_xlabel(xlabels[col], fontsize=11, labelpad=9)
    footer = fig.add_subplot(grid[2, :])
    footer.axis("off")
    handles = [
        Line2D([], [], color=blue, marker="o", lw=2, label="Encrypted CAM"),
        Line2D(
            [],
            [],
            color=blue,
            marker="D",
            mfc="white",
            mew=2,
            ls="",
            label="Shared baseline",
        ),
        Line2D([], [], color=red, ls="--", label="Risk limit"),
    ]
    footer.legend(
        handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=10
    )
    footer.text(
        0.5,
        0,
        "Independent y-ranges; pink = risk violation; rejected = outside approximation domain. Delta-v is a fuel proxy.",
        transform=footer.transAxes,
        ha="center",
        va="bottom",
        fontsize=9,
        color="#475569",
    )
    fig.suptitle(
        f"Encrypted CAM: fuel and collision-risk ablations\n{ABLATION_CASE.replace('/', '/CDM ')}; one parameter varies per column, temperature fixed at $10^{{-4}}$ (m/s)$^2$",
        fontsize=14,
    )
    return _save(fig, folder, "plot3_ablations")
