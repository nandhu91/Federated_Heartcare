import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------
# Simple Statistical Drift Detection (Mean Shift)
# ---------------------------------------------

# Simulated heart-rate stream
np.random.seed(42)
normal_phase = np.random.normal(70, 2, 100)
drift_phase = np.random.normal(90, 2, 100)  # lifestyle change

data_stream = np.concatenate([normal_phase, drift_phase])

window_size = 20
threshold = 10  # drift sensitivity

drift_point = None

for i in range(window_size, len(data_stream)):
    prev_window = data_stream[i-window_size:i]
    current_value = data_stream[i]

    if abs(np.mean(prev_window) - current_value) > threshold:
        drift_point = i
        print(f"⚠ Concept Drift Detected at index {i}")
        break

# ---------------------------------------------
# Visualization
# ---------------------------------------------
plt.figure()
plt.plot(data_stream)
if drift_point:
    plt.axvline(drift_point)
plt.xlabel("Time")
plt.ylabel("Heart Rate")
plt.title("Concept Drift Detection (Mean Shift)")
plt.show()
