from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys

import joblib
import pandas as pd


ARTIFACT_DIR = Path(__file__).resolve().parent / "final_model_v2"


def load_artifacts():
    model_energy = joblib.load(ARTIFACT_DIR / "model_energy.pkl")
    model_water = joblib.load(ARTIFACT_DIR / "model_water.pkl")
    scaler = joblib.load(ARTIFACT_DIR / "scaler.pkl")
    feature_columns = joblib.load(ARTIFACT_DIR / "feature_columns.pkl")
    return model_energy, model_water, scaler, feature_columns


def parse_date(date_text: str):
    try:
        return datetime.strptime(date_text, "%Y-%m-%d").date()
    except ValueError:
        print("Error: Date must be in YYYY-MM-DD format.")
        sys.exit(1)


def read_float(prompt: str) -> float:
    raw = input(prompt).strip()
    try:
        return float(raw)
    except ValueError:
        print(f"Error: {prompt.rstrip(': ')} must be a number.")
        sys.exit(1)


def validate_inputs(number_of_persons, occupancy_hours, ac_usage_hours):
    if number_of_persons <= 0:
        print("Error: Number_of_Persons must be greater than 0.")
        sys.exit(1)

    if occupancy_hours < 0 or occupancy_hours > 24:
        print("Error: Occupancy_Hours must be between 0 and 24.")
        sys.exit(1)

    if ac_usage_hours < 0 or ac_usage_hours > 24:
        print("Error: AC_Usage_Hours must be between 0 and 24.")
        sys.exit(1)

    if ac_usage_hours > occupancy_hours:
        print("Error: AC_Usage_Hours must not exceed Occupancy_Hours.")
        sys.exit(1)


def build_feature_values(args):
    date_text = args.date or input("Date (YYYY-MM-DD): ").strip()
    date_value = parse_date(date_text)

    number_of_persons = (
        args.number_of_persons
        if args.number_of_persons is not None
        else read_float("Number_of_Persons: ")
    )
    average_temperature = (
        args.average_temperature_celsius
        if args.average_temperature_celsius is not None
        else read_float("Average_Temperature_Celsius: ")
    )
    occupancy_hours = (
        args.occupancy_hours
        if args.occupancy_hours is not None
        else read_float("Occupancy_Hours: ")
    )
    ac_usage_hours = (
        args.ac_usage_hours
        if args.ac_usage_hours is not None
        else read_float("AC_Usage_Hours: ")
    )

    validate_inputs(number_of_persons, occupancy_hours, ac_usage_hours)

    return {
        "Year": date_value.year,
        "Month": date_value.month,
        "Day": date_value.day,
        "Day_of_Week": date_value.weekday(),
        "Number_of_Persons": number_of_persons,
        "Average_Temperature_Celsius": average_temperature,
        "Occupancy_Hours": occupancy_hours,
        "AC_Usage_Hours": ac_usage_hours,
    }


def build_parser():
    parser = argparse.ArgumentParser(
        description="Predict energy and water consumption from resource usage inputs."
    )
    parser.add_argument("--date", dest="date", help="Date in YYYY-MM-DD format")
    parser.add_argument("--number-of-persons", dest="number_of_persons", type=float)
    parser.add_argument(
        "--average-temperature-celsius",
        dest="average_temperature_celsius",
        type=float,
    )
    parser.add_argument("--occupancy-hours", dest="occupancy_hours", type=float)
    parser.add_argument("--ac-usage-hours", dest="ac_usage_hours", type=float)
    return parser


def main():
    args = build_parser().parse_args()
    model_energy, model_water, scaler, feature_columns = load_artifacts()
    feature_values = build_feature_values(args)

    X = pd.DataFrame(
        [{column: feature_values[column] for column in feature_columns}],
        columns=feature_columns,
    )
    X_scaled = scaler.transform(X)

    energy_prediction = model_energy.predict(X_scaled)[0]
    water_prediction = model_water.predict(X_scaled)[0]

    print("===============================")
    print(f"Predicted Energy Consumed : {energy_prediction:.2f} units")
    print(f"Predicted Water Consumed  : {water_prediction:.2f} liters")
    print("===============================")


if __name__ == "__main__":
    main()
