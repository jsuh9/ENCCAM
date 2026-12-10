"""Serialization and source identity for research checkpoints."""

from pathlib import Path
import hashlib
import numpy as np


def _json_default(value):
    """Serialize NumPy arrays/scalars without dropping numerical diagnostics."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def source_fingerprint(folder):
    """Hash package sources, Go backend/dependencies and original CDM inputs."""
    folder = Path(folder)
    sources = sorted((folder / "cam").glob("*.py"))
    sources += sorted(folder.glob("*.go")) + [folder / "go.mod", folder / "go.sum"]
    sources += sorted((folder / "cdm").glob("*.cdm"))
    return hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest()
