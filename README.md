# Telco Customer Churn Prediction

A machine learning project that predicts customer churn for a telecom company using the Telco Customer Churn dataset. The notebook covers data cleaning, exploratory analysis, a preprocessing pipeline, and comparison of multiple classification models.

## Project Overview

This project builds and evaluates classifiers to predict whether a telecom customer will churn, based on account, service, and billing information. It follows a standard workflow: data inspection → cleaning → preprocessing pipeline → model training → evaluation → final model selection.

## Dataset

- **File:** `WA_Fn-UseC_-Telco-Customer-Churn.csv`
- **Target variable:** `churn` (Yes / No)
- **Dropped column:** `customerid` (identifier, not predictive)
- **Feature types:**
  - **Categorical:** service and account-related fields (e.g., contract type, internet service, payment method) plus `seniorcitizen`, which is treated as categorical
  - **Numerical:** billing and tenure fields such as `tenure`, `monthlycharges`, and `totalcharges`

## Workflow

1. **Data loading and inspection** — shape, duplicates, column types, missing values, and summary statistics for both numeric and categorical columns.
2. **Cleaning**
   - Standardized column names to lowercase with whitespace stripped.
   - Converted `totalcharges` from string to numeric (`errors="coerce"` to catch malformed entries).
   - Dropped the small number of rows (~0.16% of the data) with missing `totalcharges`.
3. **Post-cleaning EDA** — reviewed unique values across categorical columns and visualized the class distribution of `churn`.
4. **Train/test split** — 70/30 split, stratified on the target variable.
5. **Preprocessing**
   - Target column encoded with `LabelEncoder`.
   - Categorical features: one-hot encoded (`handle_unknown='ignore'` for robustness to unseen categories at deployment).
   - Numerical features: standard scaling.
   - Combined using `ColumnTransformer`.
6. **Model training and evaluation** — compared three models via classification report (precision, recall, F1):
   - Logistic Regression
   - K-Nearest Neighbors (`n_neighbors=7`, Euclidean distance)
   - Random Forest (`n_estimators=1000`, `max_depth=10`)
7. **Final model** — Logistic Regression selected as the final pipeline for training on the full training set.

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
joblib
```

Install dependencies with:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib
```

## Usage

1. Place `WA_Fn-UseC_-Telco-Customer-Churn.csv` in your data directory and update the file path in the notebook's data-loading cell.
2. Open `Telco-Customer_Churn.ipynb` in Jupyter Notebook or JupyterLab.
3. Run the cells in order from top to bottom.

## Results

The notebook prints a classification report (precision, recall, F1-score per class) for each of the three compared models on the held-out test set, letting you compare their performance on churn prediction.

## Notes / Possible Next Steps

- The final model-saving step (`Step 8: Saving the final pipeline/model and encoders`) is scaffolded but not yet completed — consider using `joblib.dump()` to persist the fitted pipeline and the target `LabelEncoder`.
- The `full_pipeline` variable is currently defined as a plain list of tuples rather than a `Pipeline` object, which will raise an error when calling `.fit()` — wrap it in `Pipeline(steps=[...])` before training the final model.
- Model selection was based on a single train/test split; cross-validation would give a more robust comparison.
- Class imbalance in `churn` was visualized but not explicitly addressed (e.g., via class weighting or resampling), which could affect recall on the minority class.
