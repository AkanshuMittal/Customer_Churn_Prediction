# Customer Churn Prediction System

Problem Statement:
This project aims to predict whether a customer is likely to leave a telecommunications service based on their demographics, tenure, contract type, internet services, and billing information. The goal is to help businesses identify customers at risk of leaving and take proactive steps to improve customer retention.

Data  Collection:
Dataset Source - https://www.kaggle.com/datasets/yeanzc/telco-customer-churn-ibm-dataset

The data consists of 33 columns and 7043 rows.

## Highlights

- Compares **10 classifiers**, each with and without **SMOTENC**
- Tunes with **GridSearchCV** and **Optuna**
- Keeps preprocessing and resampling inside the pipeline to **prevent data leakage**
- Explains predictions with **SHAP** and checks errors by customer segment
- Tracks experiments and model versions with **MLflow**
- Includes a **Streamlit** app for scoring customers

## Pipeline

```
Impute and scale  ->  SMOTENC (optional, training only)  ->  One-hot encode  ->  Model
```

- Every preprocessing step is fitted only on the training part of each CV fold.
- SMOTENC runs only during training. It never changes validation or test data.
- ID, geography and leakage columns (Churn Label, Churn Score, Churn Reason, CLTV) are not model inputs.

## Evaluation method

1. **Split:** stratified 80/20 train-test split.
2. **Tuning:** stratified 5-fold cross-validation on the training data, optimising **PR-AUC**.
3. **Comparison:** repeated stratified cross-validation (5 folds x 3 repeats) for all 20 model and sampling combinations.
4. **Selection:** among candidates within one standard error of the best PR-AUC, prefer no resampling, then the simpler model (using a manually defined order).
5. **Threshold:** highest recall with at least 0.55 precision on out-of-fold predictions. The 0.55 floor is an assumption, not a measured business cost.
6. **Final test:** only the selected model is evaluated on the test set.

## Results

**Selected model: Gradient Boosting, without SMOTENC**

CatBoost had the highest CV PR-AUC (0.6936). Gradient Boosting (0.6895) was within one standard error and ranks as simpler in the selection order.

| Cross-validation metric | Score (mean ± std) |
|---|---|
| PR-AUC | 0.6895 ± 0.016 |
| ROC-AUC | 0.8634 ± 0.0083 |

### Test set (1,409 customers)

Decision threshold: **0.285**

| Metric | Score |
|---|---|
| Recall | 77.0% |
| Precision | 54.0% |
| F1-score | 0.635 |
| Accuracy | 76.5% |
| ROC-AUC | 0.857 |
| PR-AUC | 0.674 |

| | Predicted: stay | Predicted: churn |
|---|---|---|
| **Actual: stay** | 790 | 245 |
| **Actual: churn** | 86 | 288 |

**Threshold trade-off:** at the default 0.50 threshold, recall is 55.1%, precision is 66.0% and accuracy is 80.6%. The lower threshold catches more churners but raises more false alarms. Test precision (54.0%) is slightly below the 0.55 floor, which was set on training-data predictions.

### Findings

- **SMOTENC** gave a lower CV PR-AUC for all 10 models, so the final model does not use it.
- **Optuna vs GridSearchCV:** for Gradient Boosting the gain was negligible (PR-AUC 0.6907 to 0.6908). The two searches did not use equal budgets or ranges.
- **SHAP:** the most influential features were Contract, Dependents, Tenure Months and Online Security. This describes model behaviour, not the causes of churn.

## Limitations

Error analysis on out-of-fold training predictions:

- Recall is **87.3%** for month-to-month customers.
- Recall is only **16.2%** (21 of 130) for one-year contracts and **0%** (0 of 39) for two-year contracts.
- 900 of the 963 false alarms are month-to-month customers.

The model is therefore **not reliable for finding churners on long-term contracts**. Repeated CV also reuses the data used for tuning, so it is not nested cross-validation.

## Project structure

```
├── app.py                      # Streamlit app
├── requirements.txt
├── src/
│   ├── features.py             # feature lists and cleaning
│   ├── components/
│   │   ├── data_ingestion.py       # training entry point
│   │   ├── data_transformation.py  # preprocessing pipeline
│   │   ├── model_space.py          # models and search spaces
│   │   ├── model_trainer.py        # tuning, selection, threshold
│   │   └── explainability.py       # SHAP and error analysis
│   ├── pipeline/predict_pipeline.py
│   ├── experiment_tracking.py  # MLflow setup
│   ├── model_registry.py       # model versioning
│   └── utils.py, logger.py, exception.py
├── tests/
└── reports/                    # generated results
```

## How to run

Tested with Python 3.11 on Windows.

**1. Install**

```bash
python -m venv venv
venv\Scripts\activate          # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

**2. Add the data**

Save the dataset as `notebook/data/customer_churn.csv`. The code expects column names such as `Tenure Months`, `Contract` and `Churn Value` (see `src/features.py`).

**3. Run the tests**

```bash
pytest -q
```

**4. Train**

```bash
python -m src.components.data_ingestion --trials 30
```

This takes a while because it tunes 20 combinations. Results may differ slightly with other library versions.

**5. View experiments**

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

**6. Activate a model and start the app**

```bash
python -m src.model_registry promote 1    # use the version number printed after training
streamlit run app.py
```

## Tech stack

Python, Pandas, NumPy, Scikit-learn, imbalanced-learn, XGBoost, CatBoost, Optuna, SHAP, MLflow, Streamlit, Pytest
