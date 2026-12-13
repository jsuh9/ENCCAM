"""Execute main.ipynb with IPython in-process and save rich outputs.

Usage: python execute_notebook.py
This avoids Jupyter kernel/socket startup in restricted Windows environments.
It runs the notebook's actual cells; exceptions stop execution.
"""

from pathlib import Path
import io
import os

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
for key, sub in [("IPYTHONDIR", "ipython"), ("MPLCONFIGDIR", "matplotlib")]:
    folder = ROOT / ".cache" / sub
    folder.mkdir(parents=True, exist_ok=True)
    os.environ[key] = str(folder)
os.environ["MPLBACKEND"] = "Agg"

import matplotlib.pyplot as plt
import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from IPython.display import Image, display


def show_figures(*args, **kwargs):
    """Capture open Matplotlib figures as notebook outputs, then close them."""
    for number in plt.get_fignums():
        buffer = io.BytesIO()
        plt.figure(number).savefig(buffer, format="png", dpi=110, bbox_inches="tight")
        display(Image(data=buffer.getvalue()))
    plt.close("all")


def main():
    """Execute notebook cells in order and persist outputs even when a cell fails."""
    plt.show = show_figures
    notebook = nbformat.read(ROOT / "main.ipynb", as_version=4)
    shell = InteractiveShell.instance()
    shell.user_ns["__name__"] = "__main__"
    count = 0
    # Remove stale execution results before starting this fresh run.
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    try:
        for index, cell in enumerate(notebook.cells):
            if cell.cell_type != "code":
                continue
            count += 1
            print(f"Executing notebook cell {index}", flush=True)
            with capture_output() as captured:
                result = shell.run_cell(cell.source, store_history=True)
            cell.execution_count = count
            for name, text in [
                ("stdout", captured.stdout),
                ("stderr", captured.stderr),
            ]:
                if text:
                    cell.outputs.append(
                        nbformat.v4.new_output("stream", name=name, text=text)
                    )
            for rich in captured.outputs:
                cell.outputs.append(
                    nbformat.v4.new_output(
                        "display_data", data=rich.data, metadata=rich.metadata
                    )
                )
            error = result.error_before_exec or result.error_in_exec
            if error is not None:
                cell.outputs.append(
                    nbformat.v4.new_output(
                        "error",
                        ename=type(error).__name__,
                        evalue=str(error),
                        traceback=[str(error)],
                    )
                )
                raise error
            print(f"Completed cell {index}", flush=True)
    finally:
        nbformat.write(notebook, ROOT / "main.ipynb")
    print("NOTEBOOK EXECUTION COMPLETE", flush=True)


if __name__ == "__main__":
    main()
