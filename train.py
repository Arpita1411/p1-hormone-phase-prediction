import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import classification_report
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

df = pd.read_csv("biosensor_data.csv")
print(df.shape)
print(df["label"].value_counts())

X = df.drop(columns=["timestamp", "label"])
y = df["label"]  # 0=follicular, 1=ovulatory, 2=luteal

# Split FIRST so SMOTE/scaling never see the test set (avoids data leakage)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

pipe = ImbPipeline([
    ("scale", StandardScaler()),
    ("smote", SMOTE(random_state=42)),
    ("rf", RandomForestClassifier(random_state=42)),
])
param_grid = {"rf__n_estimators": [100, 200], "rf__max_depth": [None, 10, 20]}
grid = GridSearchCV(pipe, param_grid, cv=5, scoring="f1_macro", n_jobs=-1)
grid.fit(X_train, y_train)
best = grid.best_estimator_
print("Best params:", grid.best_params_)

y_pred = best.predict(X_test)
print(classification_report(y_test, y_pred))
print("CV macro-F1 (train):", round(grid.best_score_, 3))

# SHAP on the fitted forest, using scaled test features
rf = best.named_steps["rf"]
X_test_scaled = best.named_steps["scale"].transform(X_test)
explainer = shap.TreeExplainer(rf)
sv = explainer.shap_values(X_test_scaled)
# shap returns list (older) or 3D array (newer); average |SHAP| over classes
sv = np.array(sv)
if sv.ndim == 3 and sv.shape[0] == len(X_test_scaled):   # (samples, features, classes)
    sv = np.transpose(sv, (2, 0, 1))
shap.summary_plot(list(sv), X_test_scaled, feature_names=X.columns.tolist(),
                  max_display=5, show=False)
plt.tight_layout()
plt.savefig("shap_summary.png", dpi=150)
print("saved shap_summary.png")
