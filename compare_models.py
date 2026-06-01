import os
import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


artifact_dir = "model_artifacts"
if not os.path.exists(artifact_dir):
    raise FileNotFoundError(f"Missing {artifact_dir} directory")


def load_split(name):
    return joblib.load(os.path.join(artifact_dir, f"{name}.joblib"))


X_test_energy = load_split("X_test_energy")
y_test_energy = load_split("y_test_energy")
X_test_water = load_split("X_test_water")
y_test_water = load_split("y_test_water")

X_train_energy = load_split("X_train_energy")
y_train_energy = load_split("y_train_energy")
X_train_water = load_split("X_train_water")
y_train_water = load_split("y_train_water")


def load_or_train_lr(model_path, X_train, y_train):
    if os.path.exists(model_path):
        return joblib.load(model_path)

    model = LinearRegression()
    model.fit(X_train, y_train)
    joblib.dump(model, model_path)
    return joblib.load(model_path)


lr_energy = load_or_train_lr(
    os.path.join(artifact_dir, "lr_energy.pkl"),
    X_train_energy,
    y_train_energy,
)
lr_water = load_or_train_lr(
    os.path.join(artifact_dir, "lr_water.pkl"),
    X_train_water,
    y_train_water,
)
rf_energy = joblib.load(os.path.join(artifact_dir, "rf_energy.pkl"))
rf_water = joblib.load(os.path.join(artifact_dir, "rf_water.pkl"))
xgb_energy = joblib.load(os.path.join(artifact_dir, "xgb_energy.pkl"))
xgb_water = joblib.load(os.path.join(artifact_dir, "xgb_water.pkl"))


def evaluate(model, X_test, y_test):
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = mean_squared_error(y_test, preds) ** 0.5
    r2 = r2_score(y_test, preds)
    return mae, rmse, r2


def build_rows(target, metrics):
    return [
        {
            "target": target,
            "model": "Linear Regression",
            "mae": metrics["lr"][0],
            "rmse": metrics["lr"][1],
            "r2": metrics["lr"][2],
        },
        {
            "target": target,
            "model": "Random Forest",
            "mae": metrics["rf"][0],
            "rmse": metrics["rf"][1],
            "r2": metrics["rf"][2],
        },
        {
            "target": target,
            "model": "XGBoost",
            "mae": metrics["xgb"][0],
            "rmse": metrics["xgb"][1],
            "r2": metrics["xgb"][2],
        },
    ]


def print_table(title, rows):
    print(f"=== {title} Prediction ===")
    print(f"{'Model':<20}{'MAE':>10}{'RMSE':>10}{'R²':>10}")
    for row in rows:
        print(
            f"{row['model']:<20}"
            f"{row['mae']:>10.4f}"
            f"{row['rmse']:>10.4f}"
            f"{row['r2']:>10.4f}"
        )
    best_row = max(rows, key=lambda r: r["r2"])
    print(f"Best Model: {best_row['model']}\n")
    return best_row["model"]


metrics_energy = {
    "lr": evaluate(lr_energy, X_test_energy, y_test_energy),
    "rf": evaluate(rf_energy, X_test_energy, y_test_energy),
    "xgb": evaluate(xgb_energy, X_test_energy, y_test_energy),
}
metrics_water = {
    "lr": evaluate(lr_water, X_test_water, y_test_water),
    "rf": evaluate(rf_water, X_test_water, y_test_water),
    "xgb": evaluate(xgb_water, X_test_water, y_test_water),
}

rows_energy = build_rows("Energy", metrics_energy)
rows_water = build_rows("Water", metrics_water)

best_energy = print_table("Energy", rows_energy)
best_water = print_table("Water", rows_water)

comparison_df = pd.DataFrame(rows_energy + rows_water)
comparison_df.to_csv(os.path.join(artifact_dir, "model_comparison.csv"), index=False)

best_model_names = {"energy": best_energy, "water": best_water}
joblib.dump(best_model_names, os.path.join(artifact_dir, "best_model_names.pkl"))
