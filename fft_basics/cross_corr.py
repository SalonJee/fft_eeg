import numpy as np
from scipy import signal

x = np.array([0, 1, -1, 3, -2, 0])
y = np.array([0, 0, 1, -1, 3, -2])

# Perform cross-correlation
r = signal.correlate(x, y)

# Calculate lags
lags = signal.correlation_lags(len(x), len(y))

# Normalize the cross-correlation
normFactor = np.sqrt(np.sum(x**2)) * np.sqrt(np.sum(y**2))
r = r / normFactor

print( normFactor)
print(r)