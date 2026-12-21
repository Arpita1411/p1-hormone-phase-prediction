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
**Status:** The full pipeline runs end to end and is tested on a synthetic dataset (made by `generate_synthetic_data.py`), so the numbers from that run are not reported here. Results on a real dataset will be added here.

## Notes
- Train/test split happens **before** resampling/scaling to avoid data leakage.
