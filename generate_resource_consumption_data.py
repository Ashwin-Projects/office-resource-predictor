import pandas as pd
import numpy as np


np.random.seed(42)

num_records = 5000
start_date = pd.Timestamp("2021-01-01")
dates = pd.date_range(start=start_date, periods=num_records, freq="D")

day_of_year = dates.dayofyear.values
seasonal_temp = 30 + 8 * np.sin(2 * np.pi * (day_of_year / 365.25))
temperature_noise = np.random.normal(0, 3, num_records)
average_temperature_celsius = np.clip(seasonal_temp + temperature_noise, 15, 45)

mix_mask = np.random.rand(num_records) < 0.85
persons_low = np.random.gamma(shape=2.2, scale=25, size=num_records)
persons_high = np.random.uniform(100, 500, size=num_records)
number_of_persons = np.where(mix_mask, persons_low, persons_high)
number_of_persons = np.clip(np.round(number_of_persons), 1, 500).astype(int)

day_of_week = dates.dayofweek.values
weekend_boost = np.where(day_of_week >= 5, 1.5, 0)
occupancy_base = 4 + 0.03 * number_of_persons + np.random.normal(0, 2.5, num_records)
occupancy_hours = np.clip(occupancy_base + weekend_boost, 1, 24)
occupancy_hours = np.round(occupancy_hours, 1)

temperature_scaled = (average_temperature_celsius - 15) / 30
ac_raw = occupancy_hours * (0.15 + 0.85 * temperature_scaled)
ac_raw += np.random.normal(0, 1.2, num_records)
ac_usage_hours = np.clip(ac_raw, 0, occupancy_hours)
ac_usage_hours = np.round(ac_usage_hours, 1)

electronic_device_usage_score = 15 + 0.18 * number_of_persons + 0.6 * occupancy_hours
electronic_device_usage_score += np.random.normal(0, 8, num_records)
electronic_device_usage_score = np.clip(electronic_device_usage_score, 1, 100)
electronic_device_usage_score = np.round(electronic_device_usage_score).astype(int)

water_activity_score = 10 + 0.12 * number_of_persons + 1.5 * occupancy_hours
water_activity_score += np.random.normal(0, 8, num_records)
water_activity_score = np.clip(water_activity_score, 1, 100)
water_activity_score = np.round(water_activity_score).astype(int)

energy_units_consumed = (
    25
    + 0.7 * number_of_persons
    + 1.6 * occupancy_hours
    + 2.8 * ac_usage_hours
    + 0.45 * electronic_device_usage_score
    + 0.9 * (average_temperature_celsius - 20)
)
energy_units_consumed += 0.02 * number_of_persons * temperature_scaled
energy_units_consumed += np.random.normal(0, 12, num_records)
energy_units_consumed *= np.random.normal(1.0, 0.05, num_records)
energy_units_consumed = np.clip(energy_units_consumed, 5, None)
energy_units_consumed = np.round(energy_units_consumed, 2)

water_consumption_liters = (
    120
    + 9 * number_of_persons
    + 18 * occupancy_hours
    + 4.8 * water_activity_score
    + 1.5 * (average_temperature_celsius - 20)
)
water_consumption_liters += np.random.normal(0, 40, num_records)
water_consumption_liters *= np.random.normal(1.0, 0.06, num_records)
water_consumption_liters = np.clip(water_consumption_liters, 10, None)
water_consumption_liters = np.round(water_consumption_liters, 2)

df = pd.DataFrame(
    {
        "Date": dates,
        "Number_of_Persons": number_of_persons,
        "Average_Temperature_Celsius": np.round(average_temperature_celsius, 2),
        "Occupancy_Hours": occupancy_hours,
        "AC_Usage_Hours": ac_usage_hours,
        "Electronic_Device_Usage_Score": electronic_device_usage_score,
        "Water_Activity_Score": water_activity_score,
        "Energy_Units_Consumed": energy_units_consumed,
        "Water_Consumption_Liters": water_consumption_liters,
    }
)

df.to_csv("resource_consumption_data.csv", index=False)

print("Summary Statistics:")
print("=" * 80)
print(df.describe().to_string())

print("\nCorrelation Matrix:")
print("=" * 80)
print(df.corr(numeric_only=True).round(3).to_string())

print("\n" + "=" * 80)
print(f"Total records generated: {len(df)}")
print("CSV file saved as: resource_consumption_data.csv")
print("=" * 80)
