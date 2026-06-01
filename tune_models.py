import os
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor


artifact_dir = "model_artifacts"
if not os.path.exists(artifact_dir):
    raise FileNotFoundError(f"Missing {artifact_dir} directory")


def load_split(name):
    return joblib.load(os.path.join(artifact_dir, f"{name}.joblib"))


X_train_energy = load_split("X_train_energy")
X_test_energy = load_split("X_test_energy")
y_train_energy = load_split("y_train_energy")
y_test_energy = load_split("y_test_energy")

X_train_water = load_split("X_train_water")
X_test_water = load_split("X_test_water")
y_train_water = load_split("y_train_water")
y_test_water = load_split("y_test_water")

lr_energy = joblib.load(os.path.join(artifact_dir, "lr_energy.pkl"))
lr_water = joblib.load(os.path.join(artifact_dir, "lr_water.pkl"))


rf_param_dist = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
}

xgb_param_dist = {
    "n_estimators": [100, 200, 300],
    "learning_rate": [0.01, 0.05, 0.1],
    "max_depth": [3, 6, 9],
    "subsample": [0.7, 0.8, 1.0],
}


def tune_model(base_model, param_dist, X_train, y_train):
    search = RandomizedSearchCV(
        base_model,
        param_distributions=param_dist,
        n_iter=20,
        cv=5,
        scoring="r2",
        random_state=42,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_


def evaluate(model, X_test, y_test):
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = mean_squared_error(y_test, preds) ** 0.5
    r2 = r2_score(y_test, preds)
    return mae, rmse, r2


def build_row(model_name, model, X_test, y_test):
    mae, rmse, r2 = evaluate(model, X_test, y_test)
    return {"model": model_name, "mae": mae, "rmse": rmse, "r2": r2}


def print_table(title, rows):
    print(f"=== {title} — Final Comparison After Tuning ===")
    print(f"{'Model':<26}{'MAE':>10}{'RMSE':>10}{'R²':>10}")
    for row in rows:
        print(
            f"{row['model']:<26}"
            f"{row['mae']:>10.4f}"
            f"{row['rmse']:>10.4f}"
            f"{row['r2']:>10.4f}"
        )
    best_row = max(rows, key=lambda r: r["r2"])
    print(f"Final Best Model: {best_row['model']}\n")
    return best_row


rf_energy_tuned = tune_model(
    RandomForestRegressor(random_state=42),
    rf_param_dist,
    X_train_energy,
    y_train_energy,
)
xgb_energy_tuned = tune_model(
    XGBRegressor(random_state=42),
    xgb_param_dist,
    X_train_energy,
    y_train_energy,
)

rf_water_tuned = tune_model(
    RandomForestRegressor(random_state=42),
    rf_param_dist,
    X_train_water,
    y_train_water,
)
xgb_water_tuned = tune_model(
    XGBRegressor(random_state=42),
    xgb_param_dist,
    X_train_water,
    y_train_water,
)

rows_energy = [
    build_row("Linear Regression", lr_energy, X_test_energy, y_test_energy),
    build_row("Random Forest (Tuned)", rf_energy_tuned, X_test_energy, y_test_energy),
    build_row("XGBoost (Tuned)", xgb_energy_tuned, X_test_energy, y_test_energy),
]

rows_water = [
    build_row("Linear Regression", lr_water, X_test_water, y_test_water),
    build_row("Random Forest (Tuned)", rf_water_tuned, X_test_water, y_test_water),
    build_row("XGBoost (Tuned)", xgb_water_tuned, X_test_water, y_test_water),
]

best_energy = print_table("Energy", rows_energy)
best_water = print_table("Water", rows_water)

energy_model_map = {
    "Linear Regression": lr_energy,
    "Random Forest (Tuned)": rf_energy_tuned,
    "XGBoost (Tuned)": xgb_energy_tuned,
}
water_model_map = {
    "Linear Regression": lr_water,
    "Random Forest (Tuned)": rf_water_tuned,
    "XGBoost (Tuned)": xgb_water_tuned,
}

joblib.dump(
    energy_model_map[best_energy["model"]],
    os.path.join(artifact_dir, "best_model_energy.pkl"),
)
joblib.dump(
    water_model_map[best_water["model"]],
    os.path.join(artifact_dir, "best_model_water.pkl"),
)

final_best_model_names = {
    "energy": best_energy["model"],
    "water": best_water["model"],
}
joblib.dump(
    final_best_model_names,
    os.path.join(artifact_dir, "final_best_model_names.pkl"),
)
