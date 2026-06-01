import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


sns.set_theme(style="whitegrid")

csv_path = "resource_consumption_data.csv"
if not os.path.exists(csv_path):
    raise FileNotFoundError(f"Missing {csv_path}")

out_dir = "eda_outputs"
os.makedirs(out_dir, exist_ok=True)

df = pd.read_csv(csv_path)

print("Dataset shape:", df.shape)
print("\nColumn info:")
print(df.info())

missing = df.isna().sum()
duplicates = df.duplicated().sum()
print("\nMissing values (count per column):")
print(missing.to_string())
print("\nDuplicate records:", duplicates)

print("\nSummary statistics:")
print(df.describe(include="all").to_string())

num_cols = df.select_dtypes(include=[np.number]).columns
df[num_cols].hist(bins=30, figsize=(16, 12))
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "histograms_all_numeric.png"), dpi=150)
plt.close()

corr = df[num_cols].corr()
plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=False, cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "correlation_heatmap.png"), dpi=150)
plt.close()

plots = [
    ("Number_of_Persons", "Energy_Units_Consumed"),
    ("Number_of_Persons", "Water_Consumption_Liters"),
    ("Average_Temperature_Celsius", "Energy_Units_Consumed"),
    ("AC_Usage_Hours", "Energy_Units_Consumed"),
    ("Water_Activity_Score", "Water_Consumption_Liters"),
]

for x, y in plots:
    plt.figure(figsize=(6, 4))
    sns.scatterplot(data=df, x=x, y=y, s=10, alpha=0.6)
    plt.tight_layout()
    filename = f"scatter_{x}_vs_{y}.png"
    plt.savefig(os.path.join(out_dir, filename), dpi=150)
    plt.close()

feature_cols = [
    "Number_of_Persons",
    "Average_Temperature_Celsius",
    "Occupancy_Hours",
    "AC_Usage_Hours",
    "Electronic_Device_Usage_Score",
    "Water_Activity_Score",
]
targets = ["Energy_Units_Consumed", "Water_Consumption_Liters"]

print("\nTop features by absolute correlation:")
for target in targets:
    corrs = (
        df[feature_cols + [target]]
        .corr()[target]
        .drop(target)
        .abs()
        .sort_values(ascending=False)
    )
    print(f"\n{target}:")
    print(corrs.to_string())

print("\nAnomaly checks:")
bound_cols = {
    "Number_of_Persons": (1, 500),
    "Average_Temperature_Celsius": (15, 45),
    "Occupancy_Hours": (1, 24),
    "AC_Usage_Hours": (0, None),
    "Electronic_Device_Usage_Score": (1, 100),
    "Water_Activity_Score": (1, 100),
}
for col, (lo, hi) in bound_cols.items():
    at_lo = (df[col] == lo).sum() if lo is not None else 0
    at_hi = (df[col] == hi).sum() if hi is not None else 0
    print(f"{col}: at lower bound={at_lo}, at upper bound={at_hi}")

ac_exceed = (df["AC_Usage_Hours"] > df["Occupancy_Hours"]).sum()
print("AC_Usage_Hours > Occupancy_Hours:", ac_exceed)

print(f"\nPlots saved to: {out_dir}")
