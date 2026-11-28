import pandas as pd
import numpy as np

# For preprocessing
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline

# For model training, tuning, and evaluation
import xgboost as xgb
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report

# For model serialization
import joblib

# For file/folder handling
import os

# For experiment tracking
import mlflow


# ============================================================
# MLFLOW CONFIGURATION
# ============================================================

# Set the tracking URL for MLflow
mlflow.set_tracking_uri(public_url)
# Set the name for the experiment
mlflow.set_experiment("MLOps_tourism_experiment")

# ============================================================
# LOAD TRAINING AND TEST DATA
# ============================================================

Xtrain_path = "data/processed/Xtrain.csv"
Xtest_path = "data/processed/Xtest.csv"
ytrain_path = "data/processed/ytrain.csv"
ytest_path = "data/processed/ytest.csv"

Xtrain = pd.read_csv(Xtrain_path)
Xtest = pd.read_csv(Xtest_path)
ytrain = pd.read_csv(ytrain_path).squeeze()
ytest = pd.read_csv(ytest_path).squeeze()


# ============================================================
# DEFINE FEATURES
# ============================================================

categorical_features = [
    'TypeofContact',
    'Occupation',
    'Gender',
    'Designation'
]

numeric_features = [
    'Age',
    'NumberOfTrips',
    'MonthlyIncome',
    'CityTier',
    'NumberOfPersonVisiting',
    'PreferredPropertyStar',
    'Passport',
    'OwnCar',
    'NumberOfChildrenVisiting'
]


# ============================================================
# HANDLE CLASS IMBALANCE
# ============================================================

class_weight = (
    ytrain.value_counts()[0] /
    ytrain.value_counts()[1]
)

print("Class weight:", class_weight)


# ============================================================
# PREPROCESSING
# ============================================================

preprocessor = make_column_transformer(
    (StandardScaler(), numeric_features),
    (OneHotEncoder(handle_unknown='ignore'), categorical_features)
)


# ============================================================
# XGBOOST MODEL
# ============================================================

xgb_model = xgb.XGBClassifier(
    scale_pos_weight=class_weight,
    random_state=42
)


# ============================================================
# MODEL PIPELINE
# ============================================================

model_pipeline = make_pipeline(
    preprocessor,
    xgb_model
)


# ============================================================
# HYPERPARAMETER GRID
# ============================================================

param_grid = {
    'xgbclassifier__n_estimators': [50, 75, 100],
    'xgbclassifier__max_depth': [2, 3, 4],
    'xgbclassifier__colsample_bytree': [0.4, 0.5, 0.6],
    'xgbclassifier__colsample_bylevel': [0.4, 0.5, 0.6],
    'xgbclassifier__learning_rate': [0.01, 0.05, 0.1],
    'xgbclassifier__reg_lambda': [0.4, 0.5, 0.6],
}


# ============================================================
# MODEL TRAINING WITH MLFLOW
# ============================================================

with mlflow.start_run():

    # Hyperparameter tuning
    grid_search = GridSearchCV(
        model_pipeline,
        param_grid,
        cv=5,
        n_jobs=-1
    )

    grid_search.fit(Xtrain, ytrain)


    # ========================================================
    # LOG GRID SEARCH RESULTS
    # ========================================================

    results = grid_search.cv_results_

    for i in range(len(results['params'])):

        param_set = results['params'][i]
        mean_score = results['mean_test_score'][i]
        std_score = results['std_test_score'][i]

        with mlflow.start_run(nested=True):
            mlflow.log_params(param_set)
            mlflow.log_metric("mean_test_score",mean_score)
            mlflow.log_metric("std_test_score",std_score)

    # ========================================================
    # BEST MODEL
    # ========================================================

    mlflow.log_params(grid_search.best_params_)

    best_model = grid_search.best_estimator_

    print("Best Parameters:")
    print(grid_search.best_params_)

    # ========================================================
    # PREDICTIONS
    # ========================================================

    classification_threshold = 0.45

    y_pred_train_proba = best_model.predict_proba(Xtrain)[:, 1]

    y_pred_train = (
        y_pred_train_proba >= classification_threshold
    ).astype(int)


    y_pred_test_proba = best_model.predict_proba(Xtest)[:, 1]

    y_pred_test = (
        y_pred_test_proba >= classification_threshold
    ).astype(int)


    # ========================================================
    # MODEL EVALUATION
    # ========================================================

    train_report = classification_report(
        ytrain,
        y_pred_train,
        output_dict=True
    )

    test_report = classification_report(
        ytest,
        y_pred_test,
        output_dict=True
    )


    # ========================================================
    # LOG METRICS TO MLFLOW
    # ========================================================

    mlflow.log_metrics({

        "train_accuracy":train_report['accuracy'],
        "train_precision":train_report['1']['precision'],
        "train_recall":train_report['1']['recall'],
        "train_f1-score":train_report['1']['f1-score'],
        "test_accuracy":test_report['accuracy'],
        "test_precision":test_report['1']['precision'],
        "test_recall":test_report['1']['recall'],
        "test_f1-score":test_report['1']['f1-score']
    })


    # ========================================================
    # SAVE MODEL
    # ========================================================

    model_path = "tourism_project/deployment/best_tourism_prediction_model_v1.joblib"

    joblib.dump(
        best_model,
        model_path
    )

    print(f"Model saved at: {model_path}")

    # ========================================================
    # LOG MODEL AS MLFLOW ARTIFACT
    # ========================================================

    mlflow.log_artifact(
        model_path,
        artifact_path="model"
    )

    print("Model successfully logged to MLflow.")
