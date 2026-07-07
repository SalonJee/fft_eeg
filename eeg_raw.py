"""Example: load `chb01_15.edf` and expose the Raw object."""

from pathlib import Path
import os

from eeg_pipeline import load_edf


EDF_CANDIDATES = [
    Path("chb01_15.edf"),
    Path("dataset/chb01_15.edf"),
]


def ext_raw():
    """Load the EEG EDF file and return the MNE Raw object."""
    for candidate in EDF_CANDIDATES:
        if candidate.exists():
            edf_path = candidate
            break
    else:
        print("EDF file not found. Checked: chb01_15.edf and dataset/chb01_15.edf")
        return None

    print(f"Loading {edf_path} ...")
    raw = load_edf(str(edf_path))
    print(raw)
    print(raw.info)
    return raw


if __name__ == "__main__":
    ext_raw()