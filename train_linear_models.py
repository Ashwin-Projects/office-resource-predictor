from __future__ import annotations

import os

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATA_PATH = "resource_consumption_data.csv"
OUTPUT_DIR = "final_model_v2"

TARGET_ENERGY = "Energy_Units_Consumed"
TARGET_WATER = "Water_Consumption_Liters"

FEATURE_COLUMNS = [
    "Year",
    "Month",
    "Day",
    "Day_of_Week",
    "Number_of_Persons",
    "Average_Temperature_Celsius",
    "Occupancy_Hours",
    "AC_Usage_Hours",
]

DROP_COLUMNS = [
    "Electronic_Device_Usage_Score",
    "Water_Activity_Score",
]


def load_and_prepare_data(data_path: str = DATA_PATH):
    df = pd.read_csv(data_path)
    df = df.drop(columns=DROP_COLUMNS, errors="ignore")

    dates = pd.to_datetime(df["Date"], errors="raise")
    df["Year"] = dates.dt.year
    df["Month"] = dates.dt.month
    df["Day"] = dates.dt.day
    df["Day_of_Week"] = dates.dt.dayofweek

    X = df[FEATURE_COLUMNS]
    y_energy = df[TARGET_ENERGY]
    y_water = df[TARGET_WATER]
    return X, y_energy, y_water


def regression_metrics(y_true, predictions):
    return {
        "MAE": mean_absolute_error(y_true, predictions),
        "RMSE": mean_squared_error(y_true, predictions) ** 0.5,
        "R2": r2_score(y_true, predictions),
    }


def evaluate_target(name: str, X, y, X_train_scaled, X_test_scaled, y_train, y_test, cv):
    cv_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]
    )
    cv_scores = cross_val_score(cv_pipeline, X, y, cv=cv, scoring="r2")

    model = LinearRegression()
    model.fit(X_train_scaled, y_train)
    predictions = model.predict(X_test_scaled)
    metrics = regression_metrics(y_test, predictions)

    print(f"=== {name} Model (Linear Regression) ===")
    print(f"CV R2     : {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")
    print(f"Test MAE  : {metrics['MAE']:.4f}")
    print(f"Test RMSE : {metrics['RMSE']:.4f}")
    print(f"Test R2   : {metrics['R2']:.4f}")
    print()

    return model, cv_scores, metrics


def main():
    X, y_energy, y_water = load_and_prepare_data()

    X_train, X_test, y_energy_train, y_energy_test, y_water_train, y_water_test = (
        train_test_split(X, y_energy, y_water, test_size=0.2, random_state=42)
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    evaluate_target(
        "Energy",
        X,
        y_energy,
        X_train_scaled,
        X_test_scaled,
        y_energy_train,
        y_energy_test,
        cv,
    )
    evaluate_target(
        "Water",
        X,
        y_water,
        X_train_scaled,
        X_test_scaled,
        y_water_train,
        y_water_test,
        cv,
    )

    final_scaler = StandardScaler()
    X_scaled = final_scaler.fit_transform(X)

    final_energy_model = LinearRegression()
    final_energy_model.fit(X_scaled, y_energy)

    final_water_model = LinearRegression()
    final_water_model.fit(X_scaled, y_water)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    joblib.dump(final_energy_model, os.path.join(OUTPUT_DIR, "model_energy.pkl"))
    joblib.dump(final_water_model, os.path.join(OUTPUT_DIR, "model_water.pkl"))
    joblib.dump(final_scaler, os.path.join(OUTPUT_DIR, "scaler.pkl"))
    joblib.dump(FEATURE_COLUMNS, os.path.join(OUTPUT_DIR, "feature_columns.pkl"))

    print(f"Saved final models and scaler to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
