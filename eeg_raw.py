"""Example: load `chb01_15.edf`, extract EEG bands """


import os
import numpy as np
from eeg_pipeline import load_edf, extract_all_bands, compute_band_power


EDF_FILE = "dataset/chb01_15.edf"


def ext_raw():
    if not os.path.exists(EDF_FILE):
        print(f"EDF file not found: {EDF_FILE}")
        return

    print(f"Loading {EDF_FILE} ...")
    raw = load_edf(EDF_FILE)
    print(raw)
    print(raw.info)

    return raw  

ext_raw()