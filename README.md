# Office Resource Predictor

A machine learning project that predicts daily energy and water consumption for an office, based on a few simple inputs like number of people, temperature, and working hours.

---

## What It Does

You enter basic details about your office day:

- Date
- Number of people present
- Outside temperature
- How many hours the office was occupied
- How many hours the AC was running

And the model tells you:

- How many energy units will be consumed
- How many liters of water will be consumed

---

## Why This Was Built

Managing office resources is often reactive — bills arrive at the end of the month and there is no way to plan ahead. This project explores whether a simple ML model can give early estimates of resource usage based on observable daily factors.

---

## Project Structure

```
office-resource-predictor/
│
├── resource_consumption_data.csv       # Synthetic dataset (5000 records)
│
├── generate_resource_consumption_data.py  # Dataset generation script
├── run_eda.py                             # Exploratory data analysis
├── prepare_feature_matrices.py            # Feature engineering
├── train_linear_models.py                 # Linear Regression training
├── train_random_forest_models.py          # Random Forest training
├── train_xgb_models.py                    # XGBoost training
├── compare_models.py                      # Model comparison
├── tune_models.py                         # Hyperparameter tuning
├── predict.py                             # Prediction script
│
├── final_model_v2/
│   ├── model_energy.pkl                # Final energy model
│   ├── model_water.pkl                 # Final water model
│   ├── scaler.pkl                      # Fitted StandardScaler
│   └── feature_columns.pkl            # Feature list used during training
│
├── model_artifacts/                    # Intermediate model files and plots
└── eda_outputs/                        # EDA plots and visualizations
```

---

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/office-resource-predictor.git
cd office-resource-predictor
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn joblib
```

### 4. Run the pipeline in order

```bash
python generate_resource_consumption_data.py
python run_eda.py
python prepare_feature_matrices.py
python train_linear_models.py
python train_random_forest_models.py
python train_xgb_models.py
python compare_models.py
python tune_models.py
python predict.py
```

### 5. Or just run the predictor directly

If models are already trained and saved in `final_model_v2/`:

```bash
python predict.py
```

---

## Sample Prediction

```
Date (YYYY-MM-DD): 2026-07-01
Number_of_Persons: 35
Average_Temperature_Celsius: 38
Occupancy_Hours: 8
AC_Usage_Hours: 8

===============================
Predicted Energy Consumed : 113.15 units
Predicted Water Consumed  : 741.97 liters
===============================
```

---

## Model Performance

Three models were trained and compared. Linear Regression outperformed both Random Forest and XGBoost, which makes sense given the linear nature of the synthetic data.

| Target | Model | R² Score |
|---|---|---|
| Energy | Linear Regression | 0.9750 |
| Water | Linear Regression | 0.9893 |

---

## Dataset

The dataset was synthetically generated to simulate realistic office consumption patterns. It contains 5000 records with the following features:

| Feature | Description |
|---|---|
| Date | Calendar date |
| Number_of_Persons | People present in office |
| Average_Temperature_Celsius | Outside temperature |
| Occupancy_Hours | Hours office was in use |
| AC_Usage_Hours | Hours AC was running |
| Energy_Units_Consumed | Target — energy usage |
| Water_Consumption_Liters | Target — water usage |

> Note: The dataset is synthetic. Model accuracy on real-world data may vary.

---

## Limitations

- Data is synthetically generated, not from real office measurements
- Prediction accuracy on real data has not been validated
- Factors like number of active devices, cafeteria usage, and cleaning schedules are not currently included

---

## Possible Improvements

- Collect and train on real office consumption data
- Add a web interface using Streamlit for easier use
- Include additional features like number of active computers or cafeteria meals served
- Extend to multi-day forecasting using time series models

---

## Author

Built as a learning project to understand the end-to-end machine learning pipeline — from data generation and EDA to model training, comparison, tuning, and deployment.