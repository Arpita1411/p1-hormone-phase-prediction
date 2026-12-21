# Menstrual Phase Prediction from Biosensor Data

Classifies cycle phase (follicular / ovulatory / luteal) from wearable signals (heart rate, skin temperature, EDA, SpO2) using a Random Forest, SMOTE for class imbalance, and SHAP for interpretability.

## Data
Expects `biosensor_data.csv` with columns: timestamp, heart_rate, skin_temp, eda, spo2, label. No real data is included. Run `python generate_synthetic_data.py` to create a synthetic stand-in.

## Run
```bash
pip install -r requirements.txt
python train.py
```

## Results
_Add your real metrics here after running on the real dataset. (The `generate_synthetic_data.py` script only exists so the code can be tested; its numbers are not results.)_

## Notes
- Train/test split happens **before** resampling/scaling to avoid data leakage.
