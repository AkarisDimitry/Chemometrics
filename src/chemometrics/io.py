"""Safe loading of numeric sample arrays and caller-file lists."""

from pathlib import Path

import numpy as np


def load_samples(caller_file, *, delimiter=None):
    """Load a text list of equally shaped numeric TXT/NPY sample files."""
    caller = Path(caller_file)
    paths = [
        caller.parent / line.strip()
        for line in caller.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not paths:
        raise ValueError("Caller file contains no sample paths")
    return np.stack(
        [
            np.load(path, allow_pickle=False)
            if path.suffix.lower() == ".npy"
            else np.loadtxt(path, delimiter=delimiter)
            for path in paths
        ]
    )
