# Car Accident Severity Prediction

A comprehensive data science project that analyzes traffic accident data to predict crash severity using exploratory data analysis (EDA), feature engineering, dimensionality reduction, and multiple classification models.

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Project Workflow](#project-workflow)
  - [1. Data Preprocessing](#1-data-preprocessing)
  - [2. Exploratory Data Analysis (EDA)](#2-exploratory-data-analysis-eda)
  - [3. Outlier Detection & Handling](#3-outlier-detection--handling)
  - [4. Assigned EDA Tasks](#4-assigned-eda-tasks)
  - [5. Feature Engineering](#5-feature-engineering)
  - [6. Feature Reduction](#6-feature-reduction)
  - [7. Final Dataset Preparation](#7-final-dataset-preparation)
  - [8. Normality Testing & Scaling](#8-normality-testing--scaling)
  - [9. Model Training](#9-model-training)
  - [10. Model Evaluation](#10-model-evaluation)
- [Model Results](#model-results)
- [Key Findings](#key-findings)
- [Output Files](#output-files)
- [Saved Models](#saved-models)
- [Technologies Used](#technologies-used)
- [License](#license)

---

## Overview

This project performs end-to-end data preprocessing and exploratory analysis on a real-world traffic accidents dataset containing **209,308 crash records** with **24 features**. The goal is to prepare a clean, feature-rich dataset suitable for predicting the **most severe injury** outcome of a car accident.

The target variable `most_severe_injury` has 5 classes:
| Class | Percentage |
|---|---|
| NO INDICATION OF INJURY | 73.95% |
| NONINCAPACITATING INJURY | 15.06% |
| REPORTED, NOT EVIDENT | 7.68% |
| INCAPACITATING INJURY | 3.14% |
| FATAL | 0.17% |

---

## Dataset

- **Source**: `traffic_accidents.csv`
- **Records**: 209,308 rows (209,275 after deduplication)
- **Features**: 24 columns (14 categorical, 10 numeric)
- **Target Variable**: `most_severe_injury`

### Feature Categories

| Category | Features |
|---|---|
| **Temporal** | `crash_date`, `crash_hour`, `crash_day_of_week`, `crash_month` |
| **Environmental** | `weather_condition`, `lighting_condition`, `roadway_surface_cond` |
| **Road/Traffic** | `traffic_control_device`, `trafficway_type`, `alignment`, `road_defect` |
| **Crash Details** | `first_crash_type`, `crash_type`, `prim_contributory_cause`, `damage` |
| **Injury Metrics** | `injuries_total`, `injuries_fatal`, `injuries_incapacitating`, `injuries_non_incapacitating`, `injuries_reported_not_evident`, `injuries_no_indication` |
| **Other** | `num_units`, `intersection_related_i` |

---

## Project Structure

```
datascience_project/
├── car_accident_severity_prediction.ipynb   # Main analysis notebook (77 cells)
├── traffic_accidents.csv                    # Raw dataset
├── processed_data_correlation_reduced.csv   # Features after correlation-based reduction
├── processed_data_pca.csv                   # PCA-transformed features
├── processed_data_full.csv                  # Full cleaned dataset with engineered features
├── scaler_weights.pkl                       # StandardScaler weights for numeric features
├── log1p_transform_info.pkl                 # Log1p transformation metadata
├── saved_models/                            # Trained model weights
│   ├── logistic_regression_model.pkl
│   ├── random_forest_model.pkl
│   ├── decision_tree_model.pkl
│   ├── knn_model.pkl
│   ├── gradient_boosting_model.pkl
│   ├── best_model_gradient_boosting.pkl
│   └── preprocessing_pipeline.pkl
├── requirements.txt                         # Python dependencies
├── README.md                                # This file
└── .gitignore                               # Git ignore rules
```

---

## Installation

### Prerequisites
- Python 3.10+

### Setup

```bash
# Clone the repository
git clone https://github.com/<your-username>/car-accident-severity-prediction.git
cd car-accident-severity-prediction

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows
.\venv\Scripts\Activate.ps1
# macOS/Linux
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Dependencies

```
pandas >= 2.0.0
numpy >= 1.24.0
matplotlib >= 3.7.0
seaborn >= 0.12.0
scipy >= 1.10.0
scikit-learn >= 1.3.0
ipykernel
jupyter
notebook
```

---

## Project Workflow

### 1. Data Preprocessing

- **Missing Values**: Checked all 24 columns — no missing values found.
- **Duplicate Removal**: Identified and removed **31 duplicate rows** (209,308 → 209,275).
- **Value Standardization**: Stripped whitespace and standardized categorical values.
- **Encoding**: Applied **Label Encoding** to all 13 categorical features for numerical analysis.

### 2. Exploratory Data Analysis (EDA)

- **Descriptive Statistics**: Computed mean, median, std, quartiles for all numeric features.
- **Numeric Feature Distributions**: Histograms with KDE for all numeric columns.
- **Categorical Feature Analysis**: Bar charts showing value distributions across top categories.

### 3. Outlier Detection & Handling

Compared **4 outlier handling methods** side-by-side:

| Method | Description |
|---|---|
| **IQR Capping** | Caps values at Q1 - 1.5×IQR and Q3 + 1.5×IQR |
| **Z-Score Removal** | Removes rows with z-score > 3 |
| **Winsorization** | Clips at 5th and 95th percentiles |
| **Percentile Capping** | Caps at 1st and 99th percentiles |

**Selected**: IQR Capping — applied to all numeric features with before/after comparison visualizations.

### 4. Assigned EDA Tasks

Eight in-depth analyses were performed:

1. **Target Variable Analysis** — Class distribution, imbalance assessment (73.95% majority class), severity mapping
2. **Temporal Pattern Analysis** — Hourly crash trends, day-of-week patterns, monthly seasonality, yearly trends (2013–2025)
3. **Environmental & Road Condition Analysis** — Weather vs severity, lighting conditions, road surface, traffic control devices, trafficway type, road alignment
4. **Crash Characteristics Analysis** — First crash type, primary contributory cause, damage levels vs severity
5. **Vehicle & Units Analysis** — Number of units involved, multi-vehicle crash patterns
6. **Injury Pattern Analysis** — Injury type distributions, correlation between injury categories
7. **Interaction Analysis** — Weather × lighting, road surface × traffic control, crash type × intersection interactions
8. **Feature Engineering Insights** — Analysis of all newly created features vs severity

### 5. Feature Engineering

Created **12 new features**:

| Feature | Type | Description |
|---|---|---|
| `crash_year` | Temporal | Year extracted from crash_date |
| `crash_month_extracted` | Temporal | Month extracted from crash_date |
| `crash_day` | Temporal | Day extracted from crash_date |
| `crash_weekday` | Temporal | Day of week (0=Monday) |
| `crash_time_category` | Temporal | Morning/Afternoon/Evening/Night |
| `is_weekend` | Binary | Weekend indicator (Saturday/Sunday) |
| `is_rush_hour` | Binary | Rush hour indicator (7-9 AM, 4-7 PM) |
| `is_multi_vehicle` | Binary | Multi-vehicle crash indicator |
| `weather_risk` | Score (0-4) | Weather severity risk score |
| `lighting_risk` | Score (0-3) | Lighting condition risk score |
| `surface_risk` | Score (0-4) | Road surface risk score |
| `environmental_risk_score` | Score (0-11) | Combined environmental risk |
| `is_high_risk_crash_type` | Binary | Pedestrian/head-on/fixed object etc. |
| `is_intersection` | Binary | Intersection-related crash |
| `total_persons_involved` | Numeric | Estimated total persons in crash |

### 6. Feature Reduction

#### Correlation-Based Reduction
- Computed pairwise correlation matrix for all 37 features
- Threshold: |r| > 0.85
- **5 features removed**: `crash_month_extracted`, `weather_risk`, `lighting_risk`, `surface_risk`, `is_intersection`
- **Result**: 37 → 32 features

#### PCA (Principal Component Analysis)
- Standardized features using `StandardScaler`
- **21 components** needed to retain 95% of variance (from 32 features)
- Visualized explained variance and cumulative variance plots

### 7. Final Dataset Preparation

- Encoded target variable using `LabelEncoder` (5 classes: 0–4)
- Created two dataset options:
  - **Option 1**: Correlation-reduced features (209,275 × 32)
  - **Option 2**: PCA-transformed features (209,275 × 21)
- Applied **80/20 stratified train-test split** (167,420 train / 41,855 test)

### 8. Normality Testing & Scaling

#### Normality Test (Before Scaling)
- Analyzed skewness of 15 numeric features
- Found **3 highly skewed features** (|skew| > 1):
  - `injuries_total` (skew = 1.82)
  - `environmental_risk_score` (skew = 1.29)
  - `total_persons_involved` (skew = 1.30)

#### Log1p Transformation + StandardScaler
- Applied `log1p` transformation to highly skewed features before scaling
- Applied `StandardScaler` to all 15 numeric features
- Saved scaler weights (`scaler_weights.pkl`) for demo/inference

#### Normality Test (After Scaling)
- Highly skewed features reduced from **3 to 1**:
  - `environmental_risk_score`: 1.29 → 0.43 (now approximately symmetric)
  - `total_persons_involved`: 1.30 → 0.64 (now moderately skewed)
  - `injuries_total`: 1.82 → 1.41 (improved but still skewed)

### 9. Model Training

Trained **5 classification models** with `class_weight='balanced'` where supported to handle class imbalance:

| Model | Description |
|---|---|
| Logistic Regression | Linear baseline with balanced class weights |
| Random Forest | Ensemble of 100 decision trees |
| Decision Tree | Single tree with balanced weights |
| K-Nearest Neighbors | Instance-based learning (k=7) |
| Gradient Boosting | Sequential ensemble (100 estimators, lr=0.1) |

### 10. Model Evaluation

All models evaluated using Accuracy, Precision, Recall, F1-Score, Confusion Matrices, and Classification Reports.

---

## Model Results

| Model | Train Acc | Test Acc | Precision | Recall | F1-Score |
|---|---|---|---|---|---|
| Logistic Regression | 0.8129 | 0.8122 | 0.8688 | 0.8122 | 0.8078 |
| Random Forest | 1.0000 | 0.8909 | 0.8764 | 0.8909 | 0.8682 |
| Decision Tree | 1.0000 | 0.8560 | 0.8568 | 0.8560 | 0.8564 |
| KNN | 0.8816 | 0.8484 | 0.8083 | 0.8484 | 0.8235 |
| **Gradient Boosting** | **0.8986** | **0.8937** | **0.8715** | **0.8937** | **0.8716** |

**Best Model**: Gradient Boosting (F1-Score: 0.8716)

---

## Key Findings

- **Severe class imbalance**: 73.95% of crashes result in no injury; only 0.17% are fatal
- **Temporal patterns**: Crash frequency peaks during afternoon rush hours (3-6 PM); weekdays see more crashes than weekends
- **Environmental factors**: Clear weather and daylight have the most crashes (by volume), but adverse conditions (darkness, wet roads) show higher severity rates
- **Crash types**: Rear-end crashes are most common; pedestrian and head-on crashes have highest fatality rates
- **Feature correlations**: Strong correlations found between weather/lighting/surface conditions and their engineered risk scores, and between `crash_month` and `crash_month_extracted`
- **Dimensionality**: PCA requires 21 of 32 features to capture 95% variance, indicating moderate feature redundancy
- **Skewness**: 3 numeric features were highly skewed; log1p transformation reduced skewness in 2 of 3 features to acceptable levels
- **Best model**: Gradient Boosting achieved the highest F1-Score (0.8716) with low overfitting (train-test gap: 0.005)
- **Overfitting**: Random Forest and Decision Tree show high training accuracy (1.0) with larger generalization gaps, indicating overfitting

---

## Output Files

| File | Description | Shape |
|---|---|---|
| `processed_data_correlation_reduced.csv` | Features after removing highly correlated columns + target | 209,275 × 33 |
| `processed_data_pca.csv` | PCA-transformed features + target | 209,275 × 22 |
| `processed_data_full.csv` | Full cleaned dataset with all engineered features | 209,275 × 39 |
| `scaler_weights.pkl` | StandardScaler fitted weights for numeric features | — |
| `log1p_transform_info.pkl` | Log1p transform metadata (skewed features, feature lists) | — |

---

## Saved Models

| File | Model | Size |
|---|---|---|
| `saved_models/logistic_regression_model.pkl` | Logistic Regression | 3 KB |
| `saved_models/random_forest_model.pkl` | Random Forest (100 trees) | 339 MB |
| `saved_models/decision_tree_model.pkl` | Decision Tree | 3.6 MB |
| `saved_models/knn_model.pkl` | K-Nearest Neighbors (k=7) | 42 MB |
| `saved_models/gradient_boosting_model.pkl` | Gradient Boosting (100 estimators) | 2 MB |
| `saved_models/best_model_gradient_boosting.pkl` | Best model copy (Gradient Boosting) | 2 MB |
| `saved_models/preprocessing_pipeline.pkl` | Full preprocessing pipeline info | 3 KB |

---

## Technologies Used

- **Python 3.12**
- **pandas** — Data manipulation and analysis
- **NumPy** — Numerical computing
- **Matplotlib** — Static visualizations
- **Seaborn** — Statistical data visualization
- **SciPy** — Statistical functions
- **scikit-learn** — Label encoding, StandardScaler, PCA, train-test split, classification models (Logistic Regression, Random Forest, Decision Tree, KNN, Gradient Boosting), evaluation metrics
- **joblib** — Model serialization and persistence
- **Jupyter Notebook** — Interactive development environment

---

## License

This project is for educational and academic purposes.
