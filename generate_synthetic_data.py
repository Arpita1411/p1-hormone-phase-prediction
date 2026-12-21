"""Generate a SYNTHETIC biosensor dataset so the pipeline can be run end to end.
This is NOT real patient data. Replace biosensor_data.csv with your own data."""
import numpy as np, pandas as pd

rng = np.random.default_rng(42)
n = 1300
# imbalanced phases: 0=follicular, 1=ovulatory, 2=luteal
label = rng.choice([0, 1, 2], size=n, p=[0.45, 0.15, 0.40])
hr_shift = np.array([0.0, 1.5, 3.0])[label]
temp_shift = np.array([0.0, 0.2, 0.5])[label]
df = pd.DataFrame({
    "timestamp": pd.date_range("2025-01-01", periods=n, freq="h"),
    "heart_rate": rng.normal(68, 6, n) + hr_shift,
    "skin_temp": rng.normal(33.2, 0.4, n) + temp_shift,
    "eda": rng.normal(0.4, 0.1, n).clip(0),
    "spo2": rng.normal(97.5, 0.8, n).clip(90, 100),
    "label": label,
})
df.to_csv("biosensor_data.csv", index=False)
print("saved", df.shape)
