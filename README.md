# Student Performance Predictor

An end-to-end machine learning project that predicts a student's math score using demographic and academic-preparation information, built as a modular, production-style pipeline with a working inference API, per-prediction explainability, a subgroup fairness audit, and an interactive multi-page dashboard.

---

## 1. Project Overview

This project implements a modular machine learning pipeline that includes:

- Data ingestion from raw sources
- Data validation and schema enforcement
- Feature engineering
- Feature preprocessing using scalable pipelines
- Train-test data splitting
- Model training and evaluation
- Hyperparameter tuning and model optimization
- An inference pipeline for serving predictions on new data
- SHAP-based explainability for individual predictions
- A subgroup fairness audit across the full test set
- A FastAPI application exposing the model, metrics, and audit results as a REST API
- An interactive dashboard (Predict, Model Performance, Fairness Audit, Dataset Overview, Pipeline, About), served directly through the same API

The project focuses on building a clean, maintainable, and production-oriented ML workflow instead of a notebook-only implementation.

---

## 2. Problem Statement

The objective is to build a machine learning system capable of predicting a student's math score using demographic and academic-preparation information that would realistically be known **before** the student takes the exam.

---

## 3. Objective

To estimate a student's math score from demographic and preparatory factors, to identify which of these factors relate to academic outcomes, to make each individual prediction interpretable rather than a black-box output, to check whether the model's reasoning is applied consistently across demographic groups, and to present all of this through a single, coherent, live dashboard rather than scattered scripts and reports.

---

## 4. Problem Type

- Supervised Learning
- Regression

---

## 5. Dataset

Dataset used:
- Students Performance in Exams Dataset (1,000 records)

The dataset contains demographic and academic information related to student exam performance.

---

## 6. Input Features

### Categorical Features
- Gender
- Race/ethnicity
- Parental level of education
- Lunch type
- Test preparation course

### Numerical Features (engineered)
- `completed_prep`: binary flag, whether the student completed the test preparation course
- `standard_lunch`: binary flag, whether the student receives standard (vs. free/reduced) lunch

**Note on excluded features:** `reading_score` and `writing_score` are deliberately **not** used as input features, even though they exist in the raw dataset. These two scores come from the same exam sitting as `math_score`, the target variable, and would not be available in any realistic use case where the goal is predicting performance ahead of the exam. An earlier version of this project used them as features, which produced an artificially low error (RMSE ≈ 5.3) by essentially leaking the answer. This was identified and corrected. See Section 12 for before/after numbers.

---

## 7. Target Variable

- Math score

---

## 8. Evaluation Metrics

- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)

---

## 9. Project Structure

```text
Student-Performance-Predictor/
│
├── data/
│   ├── raw/
│   │   └── students.csv
│   ├── processed/
│       └── cleaned.csv
│
├── src/
│   ├── data/
│   │   ├── ingestion.py
│   │   ├── validation.py
│   │
│   ├── features/
│   │   ├── engineering.py
│   │   ├── preprocessing.py
│   │
│   ├── models/
│   │   ├── train.py
│   │   ├── intervals.py
│   │   ├── compare_models.py
│   │   ├── feature_ablation.py
│   │
│   ├── pipeline/
│   │   ├── training_pipeline.py
│   │   ├── predict_pipeline.py
│   │   ├── explain_pipeline.py
│   │   ├── fairness_audit.py
│   │   ├── model_card.py
│   │
│   ├── utils/
│       ├── logger.py
│
├── artifacts/
│   ├── model.pkl
│   ├── preprocessor.pkl
│   ├── background_data.pkl
│   ├── metrics.json
│   ├── intervals.json
│
├── reports/
│   ├── fairness_audit.csv
│   ├── fairness_gender.png
│   ├── fairness_race_ethnicity.png
│   ├── fairness_parental_education.png
│   ├── fairness_standard_lunch.png
│   ├── fairness_completed_test_prep.png
│   ├── model_comparison.csv
│   ├── feature_ablation.csv
│
├── app/
│   ├── app.py
│   ├── static/
│       ├── index.html
│       ├── style.css
│       ├── script.js
│
├── tests/
│   ├── test_explain_additivity.py
│   ├── test_intervals.py
│   ├── test_api.py
│   ├── test_reports.py
│   ├── test_model_card.py
│   ├── test_explainer_types.py
│
├── logs/
├── notebooks/
├── requirements.txt
├── README.md
├── MODEL_CARD.md
├── .gitignore
```

---

## 10. Pipeline Architecture

```text
Raw Data
   ↓
Data Ingestion
   ↓
Data Validation
   ↓
Feature Engineering (leakage-free)
   ↓
Train-Test Split
   ↓
Preprocessing Pipeline
   ↓
Model Training
   ↓
Hyperparameter Tuning
   ↓
Model Selection
   ↓
Model Persistence + Background Data + Metrics Summary
   ↓
Inference Pipeline  →  Explainability Pipeline
   ↓                          ↓
FastAPI REST API  ←───────────┘
   ↓
Dashboard (Predict · Model Performance · Fairness Audit · Dataset Overview · Pipeline · About)

Subgroup Fairness Audit runs standalone, on the full test set,
and its output is served through the same API.
```

---

## 11. Implementation Details

### Phase 1: Problem Definition
- Defined machine learning objective
- Identified target variable and feature groups
- Selected regression as the problem type

---

### Phase 2: Data Ingestion
- Implemented modular ingestion component
- Loaded dataset from CSV
- Standardized column names
- Saved processed dataset for downstream use

---

### Phase 3: Data Validation

Implemented validation checks for:
- Required columns
- Data types
- Missing values
- Duplicate records
- Numerical ranges

Built a fail-fast validation system to ensure data reliability before training.

---

### Phase 4: Feature Engineering (corrected)

Created engineered features using only columns that would be known in advance:
- `completed_prep`: derived from test preparation course completion
- `standard_lunch`: derived from lunch type

`reading_score` and `writing_score` are excluded from feature engineering entirely, since they are outcomes of the same exam sitting as the target variable.

---

### Phase 5: Data Preprocessing

Implemented reusable preprocessing pipelines using Scikit-learn.

#### Numerical Pipeline
- Missing value imputation using median
- Feature scaling using StandardScaler

#### Categorical Pipeline
- Missing value imputation using most frequent values
- One-hot encoding using OneHotEncoder

#### Combined Using
- ColumnTransformer, with an explicit allow-list of permitted feature columns (rather than "all columns except the target"), so no future column can silently leak into the model

#### Output

Serialized preprocessing object:

```text
artifacts/preprocessor.pkl
```

---

### Phase 6: Train-Test Splitting

- 80/20 train-test split
- Preprocessing fit on training data only
- Transformation applied to test data separately

This prevents data leakage during evaluation.

---

### Phase 7: Model Training and Evaluation

Implemented training and evaluation for:
- Linear Regression
- Random Forest Regressor

Evaluation metrics:
- RMSE
- MAE

Compared multiple models and selected the best-performing baseline model.

---

### Phase 8: Hyperparameter Tuning and Model Selection

Implemented hyperparameter optimization using:
- RandomizedSearchCV

Tuned Random Forest parameters:
- n_estimators
- max_depth
- min_samples_split
- min_samples_leaf
- max_features

Applied:
- 5-fold cross-validation

Compared tuned model performance against baseline models and selected the final best-performing model.

Serialized trained model:

```text
artifacts/model.pkl
```

A sample of the transformed training data is saved as `artifacts/background_data.pkl` (used by explainability), and a summary of every model's metrics is saved as `artifacts/metrics.json` (used by the dashboard's Model Performance page), so the dashboard always reflects the actual last training run rather than numbers hardcoded into the frontend.

---

### Phase 9: Inference Pipeline

Implemented `PredictPipeline`, which:
- Loads the saved model and preprocessor from `artifacts/`
- Accepts a single new student's details as input
- Runs the same feature engineering and preprocessing steps used during training
- Returns a predicted math score

---

### Phase 10: Explainability

Implemented `ExplainPipeline`, using SHAP, which chooses the explainer to match the model type: `LinearExplainer` for linear models and `TreeExplainer` for tree ensembles such as Random Forest. Any other model type is refused with a clear error rather than explained wrongly. It:
- Loads the saved model, preprocessor, and background data sample
- Computes exact SHAP values for a single prediction (exact for both linear and tree models, so the explanation keeps working whichever model training selects; automated tests run a Random Forest through it to prove this)
- Returns a base value (the average prediction across the background sample) and a list of each relevant feature's contribution, in math-score points, sorted by magnitude
- Each feature's contribution is the sum of its SHAP values across all of that feature's one-hot columns, including the columns for categories the student does not have. This makes the base value plus the contributions equal the prediction exactly, and automated tests verify it across all 240 possible inputs

---

### Phase 11: Subgroup Fairness Audit

Implemented `fairness_audit.py`, a standalone analysis script (`python -m src.pipeline.fairness_audit`) that extends explainability from a single prediction to the entire held-out test set, reporting for every demographic and behavioral category:

1. **Average SHAP contribution**: does the model's reasoning systematically favor or penalize this group?
2. **RMSE**: is the model's accuracy meaningfully different for this group?

**Key finding:** Race/ethnicity showed the widest spread of any feature audited. Group E averaged a **+6.78** contribution while Group A averaged **−2.30**, a swing of about 9 points between otherwise-identical students based on this category alone. Group E was also the least accurately predicted group (RMSE 17.12 vs. an overall test RMSE of 14.16), while Group D was the most accurate (RMSE 12.35). This is reported as an honest finding, not resolved or hidden. It raises a legitimate, open question about whether race/ethnicity should remain a permitted input feature at all. The audit checks on every run that its per-feature totals reproduce the model's predictions exactly, and stops if they do not.

A third column, **interval coverage**, reports how often the 80% prediction range actually contains the true score for each group. Coverage is close to the target overall (79.5%) but lower for the groups the model predicts less accurately (for example Group E at 67% and free or reduced lunch at 73%), so the range is least reliable where the model is weakest.

Results are saved to `reports/fairness_audit.csv` and served live through the dashboard's Fairness Audit page.

---

### Phase 12: REST API

Implemented a FastAPI application (`app/app.py`) exposing:
- `GET /`: health check
- `POST /predict`: accepts a student's demographic and preparation details as JSON, returns the predicted math score, an 80% prediction interval, the base value, and the per-feature contribution breakdown
- `GET /model-info`: real metrics from the last training run, read from `artifacts/metrics.json`
- `GET /fairness-audit`: the subgroup fairness audit results, read from `reports/fairness_audit.csv`
- `GET /model-comparison`: the wider eleven-model comparison, read from `reports/model_comparison.csv`
- `GET /feature-importance`: the feature ablation results, read from `reports/feature_ablation.csv`
- `GET /model-card`: the model card, assembled on each request from the real artifacts and reports
- `GET /dataset-info`: live summary statistics, computed on demand directly from `data/raw/students.csv`

Input validation for `/predict` is handled automatically through a Pydantic model (`StudentInput`), which rejects malformed or incomplete requests with a clear error before they ever reach the model. Each categorical field is restricted to the categories the model was trained on, so an unknown value (for example a misspelled group) is rejected with a 422 error instead of being silently encoded as all zeros and producing a normal-looking but wrong prediction. FastAPI also auto-generates an interactive documentation page at `/docs`.

---

### Phase 13: Interactive Dashboard

Implemented a multi-page dashboard (`app/static/`), served directly through FastAPI's static file support at `/ui/`, with a persistent sidebar and seven pages:

- **Predict**: the form, the predicted score with its 80% prediction range, and the SHAP contribution chart with an on-screen check that baseline plus contributions equals the prediction, now with one-click preset examples ("High support" / "Low support") that hold gender and race/ethnicity constant and vary only preparation-related factors, so the comparison isolates what it's meant to demonstrate
- **Model Performance**: the leakage before/after comparison, the model selection chart, headline numbers (test R², actual coverage and average width of the prediction range), the wider eleven-model comparison, and a feature ablation showing how much each feature contributes. Fetched from `/model-info`, `/model-comparison` and `/feature-importance`; each extra panel loads independently, so a missing report never breaks the page
- **Fairness Audit**: the full subgroup breakdown from Phase 11, fetched from `/fairness-audit` and rendered with the same diverging bar style used on the Predict page, and showing each group's size, RMSE and prediction-range coverage, so the visual language stays consistent across the app
- **Dataset Overview**: live stats and category distributions, fetched from `/dataset-info`
- **Model Card**: intended use, data, performance (including per group), limitations, ethical considerations and recommendations, fetched from `/model-card`
- **Pipeline**: a step-by-step walkthrough of Phases 1–12, explicitly labeled as documentation rather than a live process
- **About**: the project's story, centered on the leakage correction, the tech stack, and developer attribution with links to LinkedIn and GitHub, also shown persistently in the sidebar footer

Every page's data is fetched from a real endpoint on first visit rather than hardcoded into the frontend, so the dashboard always reflects whatever the model, audit, and dataset currently say, so retraining or re-running the audit updates what the dashboard shows without any frontend change required.

Built with plain HTML, CSS, and JavaScript (no framework, no build step), styled around a deliberate ink-and-gold design system, using Geist (an open-source typeface) rather than a default framework font.

### Phase 14: Prediction Intervals and Input Safety

A single predicted number implies more certainty than this model has, so every prediction is reported with a range.

- **Method:** 5-fold cross-validation on the training set produces out-of-fold residuals (each training student is predicted by a model that never saw them). The 10th and 90th percentiles of those errors give the offsets for an 80% interval, saved to `artifacts/intervals.json`. A prediction's interval is the prediction plus those offsets, clipped to the valid 0 to 100 range. The held-out test set is not used to build the interval, only to check it afterwards.
- **Calibration:** on the held-out test set, 79.5% of real scores fell inside the 80% interval, so the interval does what it claims. The average width is about 34 points on a 100-point scale, which honestly reflects how little five background factors can pin down.
- **Limitation:** the same offsets apply to every student, but error is not equal across groups. Measured coverage is lower for groups the model predicts less accurately (for example Group E and students on free or reduced lunch), so the interval is least reliable where the model is weakest.
- **Input safety:** categorical API inputs are restricted to trained categories (see Phase 12).

### Phase 15: Model Card

`src/pipeline/model_card.py` builds a model card (Mitchell et al., 2019, "Model Cards for Model Reporting"): a standard document stating what the model is for, what data it learned from, how it performs, and where it should not be used. It is served by `/model-card` for the dashboard and written to `MODEL_CARD.md` for GitHub (`python -m src.pipeline.model_card`).

Every number is read from the real artifacts and reports (saved metrics, prediction-interval settings, model comparison, fairness audit, feature ablation), and the output range is found by predicting every possible input combination, so the card cannot drift out of date. Only the judgement text (intended use, out-of-scope uses, ethical considerations, recommendations) is written by hand. Automated tests check that the card agrees with the saved metrics and the fairness audit.

The card states plainly that the model must not be used to make decisions about individual students, that it is trained on generated data, that it explains only about 18% of score variation, and that its reliability differs across groups.

---

## 12. Model Performance

### Before correcting data leakage

Earlier versions of this project used `reading_score` and `writing_score` as input features. Since these come from the same exam sitting as the target (`math_score`), this produced artificially low error:

| Model | RMSE | MAE |
|---|---|---|
| Linear Regression | 5.366 | 4.227 |
| Random Forest Regressor | 6.259 | 4.954 |

### After correcting data leakage (current, honest results)

With `reading_score` and `writing_score` removed, using only demographic and preparatory features:

| Model | RMSE | MAE |
|---|---|---|
| Linear Regression | 14.160 | 11.270 |
| Random Forest Regressor (default) | 15.699 | 12.345 |
| Random Forest Regressor (tuned) | 14.580 | 11.627 |

### Final Selected Model

- **Linear Regression**

The tuned Random Forest did not outperform Linear Regression on the held-out test set, so Linear Regression was automatically selected as the final model. The higher RMSE compared to the earlier (leaked) version is expected and correct, because it reflects the model being evaluated on a genuinely harder, more realistic problem. Because the final model is linear, per-prediction SHAP explanations (Phase 10) are computed exactly rather than approximated.

### Wider model comparison

`src/models/compare_models.py` evaluates eleven regression models (including Ridge, Lasso, gradient boosting, k-nearest neighbors, support vector regression and a small neural network) under identical conditions: the same leakage-free features and split, preprocessing refit inside every cross-validation fold, and repeated 5-fold cross-validation on the training set. Results are saved to `reports/model_comparison.csv`. The linear models performed best, and the top models differ by less than the fold-to-fold noise, so more complex models do not help. The limit comes from the information in the five features, not from the choice of algorithm.

### Feature ablation

`src/models/feature_ablation.py` refits the deployed model without each feature in turn and measures how much the cross-validated error worsens (results in `reports/feature_ablation.csv`). Lunch type matters most by a wide margin. Race/ethnicity, which raises the most sensitive questions in the fairness audit, matters little: removing it raises the cross-validated error by only about two percent, so dropping it would cost very little.

See Phase 11 above for how this accuracy breaks down across demographic subgroups, and the dashboard's Model Performance page for the same numbers presented live.

---

## 13. How to Run

### Step 1: Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Run the Training Pipeline

```bash
python -m src.pipeline.training_pipeline
```

This runs ingestion → validation → feature engineering → preprocessing → training → tuning → model selection, and saves `artifacts/model.pkl`, `artifacts/preprocessor.pkl`, `artifacts/background_data.pkl`, `artifacts/metrics.json`, and `artifacts/intervals.json`.

### Step 4: Run the Fairness Audit

```bash
python -m src.pipeline.fairness_audit
```

Saves `reports/fairness_audit.csv` and per-feature charts, used by both the standalone report and the dashboard's Fairness Audit page.

The Model Performance page reads two analysis reports (the first two commands below), and the last command writes the model card to `MODEL_CARD.md`:

```bash
python -m src.models.compare_models
python -m src.models.feature_ablation
python -m src.pipeline.model_card
```

### Step 5: Run the API and Dashboard

```bash
uvicorn app.app:app --reload
```

On startup, the server prints the exact URLs to visit:

```text
Frontend:  http://127.0.0.1:8000/ui/
API docs:  http://127.0.0.1:8000/docs
```

Visit `http://127.0.0.1:8000/ui/` for the full dashboard, or `http://127.0.0.1:8000/docs` to test the raw API.

Example direct API call:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "female",
    "race/ethnicity": "group B",
    "parental_level_of_education": "bachelor'\''s degree",
    "lunch": "standard",
    "test_preparation_course": "completed"
  }'
```

### Step 6 (optional): Run the Tests

```bash
pytest -q
```

Runs the automated tests, including a check that the explanation bars add up to the prediction for every one of the 240 possible inputs, a calibration check for the prediction intervals, and API contract tests. Requires the model to be trained first.

---

## 14. Key Concepts Demonstrated

- Modular ML system design
- Object-oriented programming in ML pipelines
- Data validation strategies
- Data leakage identification and correction
- Feature engineering with explicit, allow-list based feature selection
- Scikit-learn Pipeline and ColumnTransformer
- Train-test splitting and leakage prevention
- Multi-model evaluation
- Hyperparameter tuning using RandomizedSearchCV
- Model persistence using Joblib
- Inference pipeline design
- Model explainability using SHAP (Shapley values)
- Subgroup fairness analysis, separating model reasoning from model accuracy
- Prediction intervals from out-of-fold residuals, with calibration checked on held-out data
- Fair model comparison under identical cross-validated conditions
- Model documentation (model card) generated from real results
- Automated testing, including a regression test over all 240 possible inputs
- REST API development with FastAPI and Pydantic
- Live, data-backed dashboard design: every page reads from a real endpoint, never hardcoded
- Structured logging
- Reproducible ML workflows

---

## 15. Current Status

Development completed up to:
- Hyperparameter tuning and final model selection
- Inference pipeline
- Per-prediction explainability (SHAP)
- Subgroup fairness audit across the full test set
- FastAPI REST API with automatic request validation and metrics/audit/dataset endpoints
- Prediction intervals and strict input validation
- Full interactive dashboard with seven live, data-backed pages
- Auto-generated model card
- Automated tests for explanations, intervals and the API contract

---

## 16. Future Improvements

Planned enhancements:
- Broader automated test coverage (currently the explanation layer)
- Configuration file for paths and hyperparameters
- Interval coverage reported per demographic group in the fairness audit
- Confounding analysis (e.g. checking whether the test-preparation effect holds within each parental-education subgroup, or is partly confounded by it)
- Experiment tracking using MLflow
- Docker containerization
- CI/CD integration
- Expansion to a larger, more diverse dataset

---

## 17. Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- SHAP
- Matplotlib
- FastAPI
- Pydantic
- Uvicorn
- pytest
- HTML / CSS / JavaScript (dashboard, no framework)

---

## 18. Author

Gurnaaz Kaur Gill

[LinkedIn](https://www.linkedin.com/in/gurnaazkaur/) · [GitHub](https://github.com/GurnaazKaurGill/)