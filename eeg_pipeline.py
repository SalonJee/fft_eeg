"""Simple EEG pipeline: load EDF and extract common frequency bands.

Requires: `mne`, `numpy`, `scipy` (listed in requirements.txt).
"""
from typing import Dict, Tuple, List
import mne
import numpy as np

# Common EEG bands (Hz)
BANDS: Dict[str, Tuple[float, float]] = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 100),
}


def load_edf(path: str, preload: bool = True) -> mne.io.BaseRaw:
    """Load an EDF file and return an MNE Raw object.

    Args:
        path: Path to the EDF file.
        preload: If True, preload data into memory (default True).
    """
    raw = mne.io.read_raw_edf(path, preload=preload, verbose=False)
    return raw


def extract_band(raw: mne.io.BaseRaw, l_freq: float, h_freq: float, picks=None) -> Tuple[np.ndarray, np.ndarray]:
    """Bandpass filter the raw signal between `l_freq` and `h_freq`.

    Returns (data, times) where `data` is shape (n_channels, n_times).
    """
    raw_copy = raw.copy()
    raw_copy.filter(l_freq, h_freq, picks=picks, verbose=False)
    data, times = raw_copy.get_data(picks=picks, return_times=True)
    return data, times


def extract_all_bands(raw: mne.io.BaseRaw, picks=None, bands: Dict[str, Tuple[float, float]] = None) -> Dict[str, Dict]:
    """Extract multiple bands defined in `bands`.

    Returns a dict mapping band name to a dict with keys: `data`, `times`, `l_freq`, `h_freq`.
    """
    if bands is None:
        bands = BANDS
    out: Dict[str, Dict] = {}
    for name, (l, h) in bands.items():
        data, times = extract_band(raw, l, h, picks=picks)
        out[name] = {"data": data, "times": times, "l_freq": l, "h_freq": h}
    return out


def compute_band_power(data: np.ndarray) -> np.ndarray:
    """Compute simple band power for each channel: mean squared amplitude across time.

    `data` expected shape (n_channels, n_times).
    """
    return np.mean(data ** 2, axis=1)



if __name__ == "__main__":
    print("eeg_pipeline: import this module and call `load_edf` / `extract_all_bands` from your scripts.")
