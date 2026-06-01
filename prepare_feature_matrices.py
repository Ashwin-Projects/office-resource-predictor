import os
import pandas as pd
import numpy as np


def prepare_feature_matrices(csv_path="resource_consumption_data.csv", variance_threshold=0.01):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Missing {csv_path}")

    df = pd.read_csv(csv_path)
    df["Date"] = pd.to_datetime(df["Date"])

    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Day"] = df["Date"].dt.day
    df["Day_of_Week"] = df["Date"].dt.dayofweek

    def has_variance(group_col, target_col, threshold_ratio=variance_threshold):
        group_means = df.groupby(group_col)[target_col].mean()
        overall = df[target_col].mean()
        if overall == 0 or np.isnan(overall):
            return False
        relative_range = (group_means.max() - group_means.min()) / overall
        return relative_range >= threshold_ratio

    include_month_energy = has_variance("Month", "Energy_Units_Consumed")
    include_dow_energy = has_variance("Day_of_Week", "Energy_Units_Consumed")
    include_month_water = has_variance("Month", "Water_Consumption_Liters")
    include_dow_water = has_variance("Day_of_Week", "Water_Consumption_Liters")

    low_importance_features = ["Average_Temperature_Celsius"]

    energy_features = [
        "Number_of_Persons",
        "Average_Temperature_Celsius",
        "Occupancy_Hours",
        "AC_Usage_Hours",
        "Electronic_Device_Usage_Score",
        "Water_Activity_Score",
        "Year",
        "Day",
    ]
    water_features = [
        "Number_of_Persons",
        "Average_Temperature_Celsius",
        "Occupancy_Hours",
        "Water_Activity_Score",
        "Electronic_Device_Usage_Score",
        "Year",
        "Day",
    ]

    if include_month_energy and "Month" not in energy_features:
        energy_features.append("Month")
    if include_dow_energy and "Day_of_Week" not in energy_features:
        energy_features.append("Day_of_Week")

    if include_month_water and "Month" not in water_features:
        water_features.append("Month")
    if include_dow_water and "Day_of_Week" not in water_features:
        water_features.append("Day_of_Week")

    X_energy = df[energy_features].copy()
    X_water = df[water_features].copy()

    y_energy = df["Energy_Units_Consumed"].copy()
    y_water = df["Water_Consumption_Liters"].copy()

    metadata = {
        "energy_features": energy_features,
        "water_features": water_features,
        "include_month_energy": include_month_energy,
        "include_day_of_week_energy": include_dow_energy,
        "include_month_water": include_month_water,
        "include_day_of_week_water": include_dow_water,
        "low_importance_features": low_importance_features,
    }

    return X_energy, X_water, y_energy, y_water, metadata


if __name__ == "__main__":
    X_energy, X_water, y_energy, y_water, meta = prepare_feature_matrices()
    print("X_energy shape:", X_energy.shape)
    print("X_water shape:", X_water.shape)
    print("y_energy shape:", y_energy.shape)
    print("y_water shape:", y_water.shape)
    print("Low-importance features:", ", ".join(meta["low_importance_features"]))
