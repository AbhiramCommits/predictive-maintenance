# Predictive Maintenance

Fault classification and remaining useful life (RUL) estimation from sensor data: a synthetic pipeline, and results on the real benchmark, NASA C-MAPSS FD001.

## Problem Statement

Unplanned equipment downtime costs manufacturers billions annually. Predictive maintenance aims to forecast failures before they occur by analyzing sensor telemetry (temperature, vibration, pressure, rotational speed). This project covers two complementary tasks:

- **Fault classification** — classify whether a machine will fail given its current sensor readings
- **Remaining Useful Life (RUL) regression** — predict the number of operating cycles remaining until failure

## Project Structure

```
predictive-maintenance/
├── data/
│   ├── sensor_telemetry.csv             # Raw synthetic dataset (10k rows)
│   └── sensor_telemetry_engineered.csv  # Enriched with engineered features
├── models/
│   └── best_model.pkl                   # Best classifier serialized with joblib
├── notebooks/
│   ├── 01_eda.ipynb                     # Exploratory data analysis
│   └── 02_rul_estimation.ipynb          # RUL regression on synthetic data
├── results/
│   ├── model_comparison.csv             # Classification metric comparison table
│   ├── cmapss_fd001.csv                 # RUL results on NASA C-MAPSS FD001
│   └── cmapss_fd001.png
├── src/
│   ├── load_data.py                     # Generate synthetic sensor dataset
│   ├── feature_engineering.py           # Rolling statistics & threshold features
│   ├── train_model.py                   # Classifier training & evaluation
│   └── cmapss_fd001.py                  # RUL on NASA C-MAPSS FD001
├── requirements.txt
└── README.md
```

## RUL on NASA C-MAPSS FD001

FD001 has 100 simulated turbofan engines run to failure for training, and 100 test engines cut off earlier. The task is to say how many
cycles each test engine had left. Lower is better.

| Model | RMSE, true RUL capped at 125 | RMSE, uncapped | NASA score |
|---|---|---|---|
| Always the training mean | 41.94 | 43.07 | 33,629 |
| Ridge regression | 17.68 | 18.89 | 568 |
| Random forest | 15.60 | 16.92 | 412 |
| **Gradient boosting** | **14.15** | **15.49** | **340** |
| *Random forest, published* | *17.91* | | *480* |
| *Gradient boosting, published* | *15.67* | | *474* |
| *CNN, Babu et al. 2016* | *18.45* | | *1,287* |
| *LSTM, Zheng et al. 2017* | *16.14* | | *338* |
| *CNN, Li et al. 2018* | *12.61* | | *274* |

![Actual and predicted cycles left on the 100 test engines](results/cmapss_fd001.png)

- The published rows are as listed in Table III of [Ragab et al., 2020](https://arxiv.org/abs/2007.09868). Papers differ slightly in the cap
  (125 or 130) and the window, so read gaps of a point or so with care.
- Features: last value, mean, spread and slope of each useful sensor over the last 30 cycles. RUL is capped at 125 in training,
  because an engine shows no wear early in life.
- Gradient boosting also had the lowest cross-validation error on the training engines (15.09), so it was not picked by its test score.
- The error is largest far from failure. Close to failure, where it matters, the predictions follow the actual values well.

## Synthetic dataset

The sensor telemetry dataset (`data/sensor_telemetry.csv`) contains 10,000 observations from 100 machines with the following columns:

| Column | Description | Range |
|---|---|---|
| `machine_id` | Machine identifier | 1–100 |
| `temperature` | Operating temperature (°C) | 30–120 |
| `vibration` | Vibration amplitude | 0–10 |
| `pressure` | System pressure (psi) | 50–200 |
| `rotational_speed` | Rotational speed (RPM) | 500–3000 |
| `failure` | Binary failure label (5% positive) | 0 / 1 |

Failures are randomly assigned; the dataset serves as a **baseline** for pipeline development. Replace with a real or semi-realistic dataset for production modeling.

## Feature Engineering

The script `src/feature_engineering.py` adds the following columns:

| Feature | Description |
|---|---|
| `{sensor}_rolling_mean` | Rolling mean (window=5) per machine, for temperature/vibration/pressure |
| `{sensor}_rolling_std` | Rolling standard deviation (window=5) per machine |
| `high_vibration` | Binary flag: 1 if vibration exceeds the 75th percentile |

Output saved to `data/sensor_telemetry_engineered.csv` (10,000 × 13).

## Model Comparison (Fault Classification)

Three classifiers trained on the engineered dataset (80/20 stratified split):

| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| LogisticRegression | 0.9500 | 0.4750 | 0.5000 | 0.4872 | 0.5075 |
| DecisionTree | 0.8995 | 0.4974 | 0.4971 | 0.4972 | 0.4971 |
| RandomForest | 0.9500 | 0.4750 | 0.5000 | 0.4872 | 0.4685 |

The best model by macro F1 (**DecisionTree**) is saved to `models/best_model.pkl`. All models perform near random-chance for the minority class because failures are randomly assigned and uncorrelated with sensor values. With a realistic dataset where failures correlate with extreme sensor readings, tree-based and ensemble methods are expected to significantly outperform logistic regression.

## RUL on synthetic data

A synthetic run-to-failure dataset was generated in the style of C-MAPSS (100 machines, 4 sensors, variable lifecycles). A RandomForestRegressor was trained with a group-aware (machine-level) train/test split:

| Split | RMSE | R² |
|---|---|---|
| Train | 7.93 | 0.8962 |
| Test | 11.08 | 0.8033 |

The notebook `notebooks/02_rul_estimation.ipynb` has the method and plots of predicted and actual RUL.

## Setup & Usage

```bash
# Create virtual environment and install dependencies
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 1. Generate the synthetic dataset
python src/load_data.py

# 2. Engineer features
python src/feature_engineering.py

# 3. Train and evaluate classifiers
python src/train_model.py

# 4. RUL on NASA C-MAPSS FD001 (downloads 12 MB on the first run)
python src/cmapss_fd001.py

# 5. Launch Jupyter notebooks
jupyter notebook notebooks/01_eda.ipynb
jupyter notebook notebooks/02_rul_estimation.ipynb
```

## What I learned

- **Simple features go a long way.** Gradient boosting on 30-cycle summaries beat the published LSTM on FD001, but not the best CNN.
- **Labels matter.** On the synthetic classification data failures are random, so no model could beat chance. No tuning fixes that.

## Dependencies

- Python 3.8+
- scikit-learn
- pandas
- numpy
- matplotlib
- seaborn
- jupyter
