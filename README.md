# AE-201 Capstone — Wadi Fitness Clubs: Membership Non-Renewal Prediction

## 📌 Project Overview
This project addresses a binary classification problem for **Wadi Fitness Clubs** to predict whether a member will renew their membership or lapse (`lapsed`: `1` = non-renewal, `0` = renewal) prior to their next expiry month. 

The primary business objective is to optimize a monthly retention calling campaign under strict operational and financial constraints:
- **Call Cost:** 25 SAR per member contacted
- **Churn Loss:** 600 SAR per lapsed membership
- **Retention Success Rate:** 25% when a risky member is contacted
- **Monthly Capacity:** Maximum 20% of expiring memberships can be contacted each month
- **Break-Even Probability Threshold:** $1/6 \approx 16.67\%$

---

## 📊 Dataset Description
The dataset (`wadi_renewals.csv`) contains **12,000 membership expiry records** across **16 columns** covering multiple branches (`WADI-A` through `WADI-H`) from January 2025 to June 2026:
- **Identifiers & Dates:** `row_id`, `member_id`, `period_end`
- **Demographics & Plan Info:** `club`, `plan` (monthly, quarterly, annual, student), `joined_channel` (app, corporate, walk_in, referral), `payment_method` (cash, card, direct_debit), `age` (contains ~11.07% missing values, excluded for data minimization), `price_sar`, `tenure_months`
- **Behavioral & Engagement Metrics:** `visits_last_30d`, `visits_prev_30d`, `complaints_90d`
- **Target & Post-Outcome Fields:** `lapsed` (Target), `exit_survey_score`, `member_lapse_rate`

---

## 🛠️ Methodology & Pipeline

### 1. Chronological Data Splitting
To prevent temporal leakage and mirror real-world deployment, the dataset is split chronologically:
- **Development Set (80% of months):** Jan 2025 – Feb 2026 (9,467 records; ~22.35% lapse rate)
- **Hold-out Test Set (20% of months):** Mar 2026 – Jun 2026 (2,533 records)
- **Cross-Validation:** 4 expanding chronological folds using `TimeSeriesSplit(n_splits=4, gap=1)` with a 1-month gap between training and validation windows.

### 2. Data Leakage Audit
An audit was conducted on the development set to detect post-outcome leakage:
- `exit_survey_score` is only populated after a member lapses, inflating validation ROC AUC to **0.9999**.
- `member_lapse_rate` aggregates historical/future outcomes per member, inflating ROC AUC to **0.9123**.
- Both features were strictly excluded, leaving **9 safe pre-expiry features** (`club`, `plan`, `joined_channel`, `payment_method`, `tenure_months`, `visits_last_30d`, `visits_prev_30d`, `price_sar`, `complaints_90d`).

### 3. Preprocessing & Modeling
Built using `scikit-learn` Pipelines and `ColumnTransformer`:
- **Numerical Features:** Median imputation with missingness indicators (`SimpleImputer`) + `StandardScaler` (for linear models).
- **Categorical Features:** Most-frequent imputation + `OneHotEncoder(handle_unknown='ignore')`.
- **Models Evaluated:**
  1. **No Action Baseline:** Zero calls made (0 SAR incremental savings).
  2. **Low Visits Rule Baseline:** Contact members with $\le 5$ visits in the last 30 days (up to the 20% monthly cap).
  3. **Logistic Regression:** Regularized linear classifier (`C=0.1`).
  4. **Histogram-Based Gradient Boosting (`HistGradientBoostingClassifier`):** Tree-based ensemble (`max_iter=120`, `max_leaf_nodes=15`, `l2_regularization=2`).

---

## 📈 Cross-Validation Results (Development Set)

| Model | Mean AP (PR-AUC) | Mean ROC-AUC | Mean Saving / Row (SAR) |
| :--- | :---: | :---: | :---: |
| **Logistic Regression** | **0.5222 ± 0.0227** | **0.7789 ± 0.0115** | **10.47 ± 1.42** |
| **Gradient Boosting** | 0.4853 ± 0.0378 | 0.7596 ± 0.0156 | 9.58 ± 1.30 |
| **Low Visits Rule** | 0.4066 ± 0.0415 | 0.7215 ± 0.0132 | 8.63 ± 1.39 |
| **No Action** | 0.2297 ± 0.0251 | 0.5000 ± 0.0000 | 0.00 ± 0.00 |

**Key Takeaway:** Logistic Regression achieved the highest Average Precision (**0.5222**), ROC-AUC (**0.7789**), and expected financial savings (**10.47 SAR per expiring membership**), outperforming both the heuristic rule baseline and Gradient Boosting.

---

## 📁 Repository Structure
```text
├── AE_201_Capstone.ipynb    # Main Jupyter/Colab notebook with EDA, modeling, and evaluation
├── wadi_renewals.csv        # Dataset (automatically downloaded if not present locally)
├── results/                 # Generated evaluation artifacts
│   ├── leakage.csv          # Data leakage audit results
│   └── fold_metrics.csv     # Cross-validation performance metrics across all models
└── README.md                # Project documentation
```

- SDAIA Academy: https://github.com/SDAIAAcademy

- Course Resources: https://github.com/SDAIAAcademy/ae-201
