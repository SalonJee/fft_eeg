import numpy as np
import matplotlib.pyplot as plt

# Create Input Signal

# Define input components: DC and two sinusoidal signals
A = np.array([-1, 3, 2])     # Amplitudes (V)
f = np.array([0, 1, 3])      # Frequencies (Hz)
phi = np.array([np.pi/2, np.pi/4, 0])  # Phases (rad)

T = 1    # Signal duration (s)
fs = 8   # Sampling frequency (Hz)

# Create sampled signal
N = int(T * fs)    # Number of samples
n = np.arange(N)   # Sample indices

# Initialize signal array
x = np.zeros(N)

# Construct the signal as a sum of sinusoids
for i in range(len(A)):
    x += A[i] * np.sin(2 * np.pi * f[i] * n / fs + phi[i])

# Compute DFT
def dft(x):
    """ Compute the Discrete Fourier Transform (DFT) of a real input signal. """
    N = len(x)
    n = np.arange(N).reshape(1, N) # Create row vector
    phi = 2 * np.pi * n.T * n / N  # Compute angles for DFT matrix

    # Compute cosine and sine frequency components
    a = (2 / N) * np.dot(np.cos(phi), x)
    b = (2 / N) * np.dot(np.sin(phi), x)
    return a, b

a, b = dft(x)  # Compute DFT

# Set very small values to 0 to mitigate numerical errors
threshold = 1e-10
a[np.abs(a) < threshold] = 0
b[np.abs(b) < threshold] = 0

# Analyze Frequency Components
Amp = np.sqrt(a**2 + b**2)   # Compute amplitude of signal components
Amp[0] = a[0] / 2            # DC component amplitude correction

phase = np.arctan(a/b)       # Compute phase (corrected formula)
phase[0] = np.nan            # Set DC component phase to NaN

# Frequency axis adjustment for visualization
frq = np.fft.fftfreq(N, d=1/fs)  # Compute frequency axis
frq = np.fft.fftshift(frq)       # Rearrange for plotting
Amp = np.fft.fftshift(Amp)       # Rearrange amplitudes
phase = np.fft.fftshift(phase)   # Rearrange phases

# Plot Amplitude and Phase Spectra
plt.figure(figsize=(10, 6))

plt.subplot(2, 1, 1)
markerline, stemline, baseline = plt.stem(frq, Amp, linefmt='b', markerfmt='bo', basefmt="k-")
plt.xlabel('Frequency (Hz)')
plt.ylabel('Amplitude (V)')
plt.title('Amplitude Spectrum')
plt.grid()

plt.subplot(2, 1, 2)
markerline, stemline, baseline = plt.stem(frq, phase, linefmt='r', markerfmt='ro', basefmt="k-")
plt.xlabel('Frequency (Hz)')
plt.ylabel('Phase (rad)')
plt.title('Phase Spectrum')
plt.grid()

plt.tight_layout()
plt.show()
