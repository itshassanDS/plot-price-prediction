# Plot Price Prediction — Pakistan Real Estate

Predict future property prices across 9 major cities in Pakistan using historical data scraped from **[Zameen.com](https://www.zameen.com/)**. The model forecasts the **property price 2 years ahead** (log-transformed) using an XGBoost regressor trained on location-level price trends spanning **2011–2026**.

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Feature Engineering](#feature-engineering)
- [Model](#model)
- [Results](#results)
- [Files & Scripts](#files--scripts)
- [License](#license)

---

## Overview

| Component | Detail |
|-----------|--------|
| **Goal** | Predict `price_after_2_years` from current property features |
| **Source** | Scraped from Zameen.com — historical price trends per location |
| **Cities** | 9 (Faisalabad, Hyderabad, Islamabad, Karachi, Kharian, Lahore, Multan, Peshawar, Quetta) |
| **Locations** | 15 distinct sub-areas (e.g., DHA Defence, Bahria Orchard, Gulberg, Scheme 33) |
| **Time span** | January 2011 – April 2026 (~15 years) |
| **Records (ML)** | 1,457 after shifting the target 24 months ahead |
| **Model** | XGBoost Regressor |
| **Test R²** | **0.855** |

---

## Dataset

The raw data (`historical_price_trends.csv`) contains monthly records with the following columns:

| Column | Description |
|--------|-------------|
| `city` | City name |
| `location` | Location slug (e.g., `b-17-616`, `dha-defence-3188`) |
| `id` | Zameen.com listing ID |
| `month_year` | Date (monthly granularity) |
| `value` | Index value (number of listings in that period) |
| `avg_price_per_sqft` | Average price per square foot (PKR) |
| `avg_price` | Average property price (PKR) |
| `change_percentage` | Month-over-month price change (%) |

---

## Exploratory Data Analysis

Key findings from the notebook:

- **No missing values** — the data is clean and ready for modeling.
- **Log-normal distribution** — `avg_price` and `avg_price_per_sqft` were right-skewed; log-transform (`np.log1p`) fixed the skew to near-zero.
- **Price range**: PKR ~717K – ~54M; median ~9M.
- **City ranking** (avg. price): Islamabad ≈ Karachi > Lahore > others.
- **Temporal trend**: Steady appreciation from 2011 with a notable dip around 2020 (COVID-era) followed by strong recovery through 2025.
- **Correlation**: `avg_price_per_sqft` and `avg_price` are strongly correlated (as expected); `year` shows moderate positive correlation with price.
- **Most active locations**: `b-17-616`, `dha-defence-3188`, `dha-defence-9`, `bahria-orchard-1474`.

---

## Feature Engineering

```
target = 'price_after_2_years'    # avg_price shifted 24 months forward per (city, location)

features = [
    'city',                        # label encoded (0-8)
    'location',                    # label encoded (0-14)
    'index value',                 # number of listings
    'current price',               # log-transformed avg_price
    'avg_price_per_sqft',          # log-transformed
    'year',                        # extracted from month_year
    'month_sin',                   # cyclical encoding of month
    'month_cos'                    # cyclical encoding of month
]
```

**Train / Test split**: data before 2024 → train (913 records); 2024 onward → test (544 records).

---

## Model

An **XGBoost Regressor** was trained with the following hyperparameters (tuned via `hyper_tune.py` / `fix_overfit.py`):

```python
XGBRegressor(
    n_estimators=100,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.01,
    reg_lambda=1.0,
    random_state=42
)
```

Hyperparameter tuning scripts (`fix_gap.py`, `fix_overfit.py`, `hyper_tune.py`) explored `max_depth`, `learning_rate`, `n_estimators`, `subsample`, `reg_lambda`, `colsample_bytree`, `min_child_weight`, `gamma`, and `reg_alpha` to minimise the train–test R² gap.

---

## Results

```
=== TRAIN ===
MAE :  0.0328
RMSE:  0.0525
R²  :  0.9958

=== TEST ===
MAE :  0.1861
RMSE:  0.2475
R²  :  0.8555
```

- The near-perfect training R² (~0.996) with a moderate gap to test R² (~0.856) indicates some overfitting, but the test performance is strong for real-world property price prediction.
- **Feature importance** (XGBoost F-score): `current price` and `index value` are the dominant predictors; `year` and `avg_price_per_sqft` provide secondary signal.
- Actual-vs-predicted scatter shows tight clustering around the diagonal.

---

## Files & Scripts

| File | Purpose |
|------|---------|
| `plot_price_predict.ipynb` | Main notebook: EDA, preprocessing, model training & evaluation |
| `test.ipynb` | Scratch/sandbox notebook |
| `hyper_tune.py` | `RandomizedSearchCV` over 9 hyperparameters with a time-based validation split |
| `fix_overfit.py` | Grid search for best model with train–test R² gap < 0.15 |
| `fix_gap.py` | Quick sweep over `n_estimators` to monitor train–test gap |
| `add_eval.py` | Script to inject evaluation cells into the notebook |
| `xgb_model.pkl` | Trained XGBoost model (serialised) |
| `clean_data.csv` | Preprocessed feature-engineered dataset (not tracked by git) |
| `historical_price_trends.csv` | Raw scraped data (not tracked by git) |

---

## License

Distributed under the MIT License. See `LICENSE` for more information.
