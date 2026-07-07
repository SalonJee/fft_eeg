"""Cross-correlate raw EEG channels and save plots to cross_corr_graphs/."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from eeg_raw import ext_raw

OUT_DIR = Path("cross_corr_graphs")
MAX_CHANNELS = 4
SAMPLE_LIMIT = 20000


def compute_cross_corr(x: np.ndarray, y: np.ndarray):
    """Compute normalized cross-correlation and lags for two 1D signals."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if len(x) != len(y):
        raise ValueError("Signals must have the same length")

    x = x - np.mean(x)
    y = y - np.mean(y)

    x_std = np.std(x)
    y_std = np.std(y)
    if x_std > 0:
        x = x / x_std
    if y_std > 0:
        y = y / y_std

    corr = signal.correlate(x, y, mode="full")
    lags = signal.correlation_lags(len(x), len(y), mode="full")
    return lags, corr


def main():
    OUT_DIR.mkdir(exist_ok=True)

    raw = ext_raw()
    if raw is None:
        raise FileNotFoundError("Unable to load the EEG EDF file")

    data = raw.get_data()
    if data.shape[0] < 2:
        raise ValueError("The EDF file must contain at least two channels")

    n_channels = min(MAX_CHANNELS, data.shape[0])
    data = data[:n_channels, :SAMPLE_LIMIT]
    ch_names = raw.ch_names[:n_channels]

    print(f"Using {n_channels} channels: {ch_names}")

    fig, axes = plt.subplots(
        nrows=max(1, n_channels - 1),
        ncols=1,
        figsize=(10, 3 * max(1, n_channels - 1)),
    )
    axes = np.atleast_1d(axes).flatten()

    for i in range(1, n_channels):
        lags, corr = compute_cross_corr(data[0], data[i])
        peak_idx = np.argmax(np.abs(corr))
        peak_lag = lags[peak_idx]
        peak_corr = corr[peak_idx]

        ax = axes[i - 1]
        ax.plot(lags, corr, color="tab:blue", linewidth=1.5)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.axvline(peak_lag, color="tab:red", linestyle="--", linewidth=1)
        ax.set_title(f"Cross-correlation: {ch_names[0]} vs {ch_names[i]}")
        ax.set_xlabel("Lag")
        ax.set_ylabel("Correlation")
        ax.grid(alpha=0.3)
        print(f"{ch_names[0]} vs {ch_names[i]}: peak corr = {peak_corr:.3f} at lag = {peak_lag}")

    fig.tight_layout()
    out_path = OUT_DIR / "eeg_channel_cross_corr.png"
    fig.savefig(out_path, dpi=200)
    print(f"Saved cross-correlation plot to {out_path}")

    time = raw.times[:SAMPLE_LIMIT]
    fig2, ax2 = plt.subplots(figsize=(12, 4))
    for idx in range(n_channels):
        ax2.plot(time, data[idx], label=ch_names[idx], linewidth=0.8)
    ax2.set_title("Raw EEG signal preview")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Amplitude")
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(OUT_DIR / "eeg_signal_preview.png", dpi=200)
    print(f"Saved signal preview to {OUT_DIR / 'eeg_signal_preview.png'}")


if __name__ == "__main__":
    main()
