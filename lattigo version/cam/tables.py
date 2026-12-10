"""Notebook timing table from the saved online measurements."""

from cam.config import SWEEPS, ABLATION_BASE


def ablation_timing_table(study, timing):
    """Display the measured mean/sample-SD timing groups as Markdown."""
    from cam.timing import REPETITIONS

    if timing["source_sha256"] != study["source_sha256"]:
        raise ValueError("Timing and design results have different source fingerprints")
    columns = []
    for name, values in SWEEPS.items():
        field = "weight_degree" if name == "degree" else name
        column = []
        for value in values:
            default = value == getattr(ABLATION_BASE, field)
            setting = "ablation_baseline" if default else f"{name}={value}"
            item = timing["summary"][setting]
            rejected = item.get("status") == "preflight_rejected"
            if not rejected and (item["repeats"] != REPETITIONS or item["cases"] != 1):
                raise ValueError(f"Incomplete timing sample: {setting}")
            mean, sd = item["mean_seconds"], item["sd_repeat_mean_seconds"]
            label = f"**{value:g}**" if default else f"{value:g}"
            column.append(
                [
                    label,
                    "N/A" if rejected else f"{mean:.3f}",
                    "N/A" if rejected else f"{sd:.3f}",
                ]
            )
        columns.append(column)
    # Three labeled groups keep the table compact; blank degree cells are not missing runs.
    lines = [
        r"| Degree | Mean (s) | SD (s) | Samples | Mean (s) | SD (s) | $\eta$ | Mean (s) | SD (s) |",
        "|--:|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for i in range(max(map(len, columns))):
        cells = [
            cell
            for column in columns
            for cell in (column[i] if i < len(column) else ["", "", ""])
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
