# Heart Disease Risk Classification

An end-to-end machine learning project for binary heart disease risk classification on the UCI Heart Disease dataset (`cleveland`, `hungarian`, `switzerland`, `va`), built with a single scikit-learn `Pipeline`, a local FastAPI REST API (`api.py`) for Postman testing, and a static web interface deployed on Vercel.

## Team Member Roles

### Member 1 — Data & Exploratory Analysis
- **Files:** `data.py`, `eda.py`, `data/`
- **Responsibilities:**
  - Load and combine the UCI Heart Disease datasets (`cleveland`, `hungarian`, `switzerland`, `va`).
  - Define the binary target variable (`0` = no risk, `1` = risk) and check class balance.
  - Perform the stratified train/test split (`stratify=y` with a fixed `random_state`) before any preprocessing or training.
  - Run exploratory data analysis and record the baseline score.

### Member 2 — Preprocessing & Environment
- **Files:** `preprocessing.py`, `requirements.txt`, `.gitignore`
- **Responsibilities:**
  - Build the `prep` step using `ColumnTransformer` (`RobustScaler` for numeric features, `OneHotEncoder` for categorical features).
  - Keep preprocessing inside the scikit-learn `Pipeline` to prevent data leakage during cross-validation.
  - Maintain pinned dependencies in `requirements.txt` and exclusions (`.venv/`, `__pycache__/`, `*.pyc`, `.DS_Store`, `*.zip`) in `.gitignore`.

### Member 3 — Model Training & Saved Artifact
- **Files:** `train.py`, `model.joblib`, `main.ipynb`
- **Responsibilities:**
  - Configure and run the cross-validated hyperparameter search (`step__param` grid, folds, scoring metric, total fits).
  - Train the final `LogisticRegression` pipeline with reproducible random seeds.
  - Save the fitted pipeline to `model.joblib` for live reloading and single-row predictions.
  - Keep `main.ipynb` updated with full outputs.

### Member 4 — Evaluation, API & Web Deployment
- **Files:** `evaluate.py`, `export_web_model.py`, `api.py`, `model_params.json`, `index.html`, `plots/`, `results/`, `README.md`
- **Responsibilities:**
  - Evaluate the saved pipeline once on the held-out test set (`accuracy: 0.804`, `f1: 0.832`, `roc_auc: 0.890`), confusion matrix, and subgroup recall (`female: 0.625`, `male: 0.894`).
  - Maintain `api.py` (FastAPI + Uvicorn) with `GET /health` and `POST /predict` for Postman testing.
  - Export pipeline parameters to `model_params.json` via `export_web_model.py` and maintain `index.html` for Vercel.
  - Curate `plots/`, `results/`, and `README.md`.

## Project Overview

- **Task:** Binary classification (`0` = no heart disease risk, `1` = heart disease risk)
- **Pipeline:** `prep` (`ColumnTransformer`: `RobustScaler` + `OneHotEncoder`) -> `model` (`LogisticRegression`)
- **Saved Model:** `model.joblib`
- **Deployment:**
  - **Vercel Static Web App:** `index.html` + `model_params.json`
  - **Local REST API (Postman):** `api.py` via Uvicorn (`GET /health`, `POST /predict`)
- **Held-Out Test Metrics (184 samples):** Accuracy `0.804` | F1 `0.832` | ROC-AUC `0.890`

## Project Structure

```text
heart-disease-ml/
├── data/
├── plots/
├── results/
├── data.py
├── eda.py
├── preprocessing.py
├── train.py
├── evaluate.py
├── export_web_model.py
├── api.py
├── model.joblib
├── model_params.json
├── index.html
├── main.ipynb
├── requirements.txt
├── .gitignore
└── README.md