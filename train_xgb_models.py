import os
import joblib
import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


artifact_dir = "model_artifacts"
if not os.path.exists(artifact_dir):
    raise FileNotFoundError(f"Missing {artifact_dir} directory")

X_train_energy = joblib.load(os.path.join(artifact_dir, "X_train_energy.joblib"))
X_test_energy = joblib.load(os.path.join(artifact_dir, "X_test_energy.joblib"))
y_train_energy = joblib.load(os.path.join(artifact_dir, "y_train_energy.joblib"))
y_test_energy = joblib.load(os.path.join(artifact_dir, "y_test_energy.joblib"))

X_train_water = joblib.load(os.path.join(artifact_dir, "X_train_water.joblib"))
X_test_water = joblib.load(os.path.join(artifact_dir, "X_test_water.joblib"))
y_train_water = joblib.load(os.path.join(artifact_dir, "y_train_water.joblib"))
y_test_water = joblib.load(os.path.join(artifact_dir, "y_test_water.joblib"))

scaler_energy = joblib.load(os.path.join(artifact_dir, "scaler_energy.joblib"))
scaler_water = joblib.load(os.path.join(artifact_dir, "scaler_water.joblib"))


def train_and_evaluate(
    X_train,
    y_train,
    X_test,
    y_test,
    feature_importance_path,
    model_path,
    cv,
):
    xgb = XGBRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=6,
        random_state=42,
    )

    cv_scores = cross_val_score(xgb, X_train, y_train, cv=cv, scoring="r2")

    xgb.fit(X_train, y_train)
    preds = xgb.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = mean_squared_error(y_test, preds) ** 0.5
    r2 = r2_score(y_test, preds)

    importances = xgb.feature_importances_
    indices = np.argsort(importances)
    labels = X_train.columns[indices]
    values = importances[indices]

    plt.figure(figsize=(8, 5))
    plt.barh(labels, values)
    plt.xlabel("Feature Importance")
    plt.tight_layout()
    plt.savefig(feature_importance_path, dpi=150)
    plt.close()

    joblib.dump(xgb, model_path)

    return cv_scores, mae, rmse, r2


cv = KFold(n_splits=5, shuffle=True, random_state=42)

cv_energy, mae_energy, rmse_energy, r2_energy = train_and_evaluate(
    X_train_energy,
    y_train_energy,
    X_test_energy,
    y_test_energy,
    os.path.join(artifact_dir, "feature_importance_xgb_energy.png"),
    os.path.join(artifact_dir, "xgb_energy.pkl"),
    cv,
)

cv_water, mae_water, rmse_water, r2_water = train_and_evaluate(
    X_train_water,
    y_train_water,
    X_test_water,
    y_test_water,
    os.path.join(artifact_dir, "feature_importance_xgb_water.png"),
    os.path.join(artifact_dir, "xgb_water.pkl"),
    cv,
)

print("=== Energy Model (XGBoost) ===")
print(f"CV R² : {cv_energy.mean():.4f} ± {cv_energy.std():.4f}")
print(f"Test MAE  : {mae_energy:.4f}")
print(f"Test RMSE : {rmse_energy:.4f}")
print(f"Test R²   : {r2_energy:.4f}")

print()
print("=== Water Model (XGBoost) ===")
print(f"CV R² : {cv_water.mean():.4f} ± {cv_water.std():.4f}")
print(f"Test MAE  : {mae_water:.4f}")
print(f"Test RMSE : {rmse_water:.4f}")
print(f"Test R²   : {r2_water:.4f}")
