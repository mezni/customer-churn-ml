
# ML System Architecture

## 1. Training Pipeline

Historical Data
    -> Data Validation
    -> Data Cleaning
    -> Feature Engineering
    -> Data Splitting
    -> Model Training
    -> Model Evaluation
    -> Model Selection
    -> Model Serialization

## 2. Prediction Pipeline

Client
    -> FastAPI
    -> Input Validation
    -> Preprocessing
    -> Trained Model
    -> Prediction Response

## 3. Architectural Principles

- Separate training from inference.
- Keep preprocessing consistent.
- Prevent data leakage.
- Make experiments reproducible.
- Version model artifacts.
- Test data and model behavior.
- Keep business logic separate from ML algorithms.

## 4. Technology Stack

Python, Pandas, NumPy, Scikit-learn,
FastAPI, MLflow, Joblib, Pytest, Ruff and Docker.

