import os
import json
import warnings
from dataclasses import dataclass
from typing import Dict, Any, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
    fbeta_score
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, GradientBoostingClassifier

warnings.filterwarnings("ignore")


# =========================
# Config
# =========================
CSV_PATH = "traffic_accidents.csv"
OUT_DIR = "ml_results"
os.makedirs(OUT_DIR, exist_ok=True)

CRITICAL_LABELS = {"FATAL", "INCAPACITATING INJURY"}

FEATURES = [
    "traffic_control_device","weather_condition","lighting_condition","roadway_surface_cond",
    "first_crash_type","trafficway_type","alignment","road_defect","crash_type",
    "intersection_related_i","prim_contributory_cause",
    "num_units","crash_hour","crash_day_of_week","crash_month"
]

TARGET_COL = "most_severe_injury"
DATE_COL = "crash_date"


# =========================
# Helpers
# =========================
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
    df = df.dropna(subset=[DATE_COL]).sort_values(DATE_COL).reset_index(drop=True)
    return df

def build_target(df: pd.DataFrame) -> pd.Series:
    return df[TARGET_COL].isin(CRITICAL_LABELS).astype(int)

def time_split(df: pd.DataFrame, train_frac: float = 0.8):
    cut = int(len(df) * train_frac)
    train = df.iloc[:cut].copy()
    test = df.iloc[cut:].copy()
    return train, test

def make_preprocessor(df_ref: pd.DataFrame, feature_cols: List[str]) -> ColumnTransformer:
    cat_cols = [c for c in feature_cols if df_ref[c].dtype == "object"]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols)
    ])

def pick_best_threshold(y_true: np.ndarray, proba: np.ndarray, beta: float = 2.0):
    # Threshold that maximizes F-beta (recall-heavy if beta>1)
    thresholds = np.linspace(0.05, 0.95, 19)
    best_t, best_score = 0.5, -1.0
    for t in thresholds:
        pred = (proba >= t).astype(int)
        score = fbeta_score(y_true, pred, beta=beta)
        if score > best_score:
            best_score = score
            best_t = t
    return float(best_t), float(best_score)

def plot_roc_pr(y_true: np.ndarray, proba: np.ndarray, model_name: str):
    # ROC
    fpr, tpr, _ = roc_curve(y_true, proba)
    plt.figure()
    plt.plot(fpr, tpr)
    plt.plot([0, 1], [0, 1])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve: {model_name}")
    plt.savefig(os.path.join(OUT_DIR, f"roc_{model_name}.png"), dpi=160, bbox_inches="tight")
    plt.close()

    # PR
    prec, rec, _ = precision_recall_curve(y_true, proba)
    plt.figure()
    plt.plot(rec, prec)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall Curve: {model_name}")
    plt.savefig(os.path.join(OUT_DIR, f"pr_{model_name}.png"), dpi=160, bbox_inches="tight")
    plt.close()

def safe_import_xgb():
    try:
        from xgboost import XGBClassifier
        return XGBClassifier
    except Exception:
        return None

def safe_import_catboost():
    try:
        from catboost import CatBoostClassifier
        return CatBoostClassifier
    except Exception:
        return None


# =========================
# Model registry (Top 5)
# =========================
def get_models() -> Dict[str, Any]:
    models = {}

    # 1) Logistic Regression
    models["logreg_balanced"] = LogisticRegression(
        max_iter=3000,
        class_weight="balanced"
    )

    # 2) Random Forest
    models["rf_balanced"] = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=5,
        n_jobs=-1,
        class_weight="balanced_subsample",
        random_state=42
    )

    # 3) HistGradientBoosting (sklearn)
    models["hgb"] = HistGradientBoostingClassifier(
        max_depth=6,
        learning_rate=0.08,
        random_state=42
    )

    # 4) XGBoost (if installed)
    XGB = safe_import_xgb()
    if XGB is not None:
        models["xgboost"] = XGB(
            n_estimators=600,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            random_state=42,
            eval_metric="logloss"
        )

    # 5) CatBoost (if installed)
    CAT = safe_import_catboost()
    if CAT is not None:
        models["catboost"] = CAT(
            depth=6,
            learning_rate=0.08,
            iterations=800,
            loss_function="Logloss",
            verbose=False,
            random_seed=42
        )

    # Fallback if optional libs not available
    if "xgboost" not in models or "catboost" not in models:
        models["gb_fallback"] = GradientBoostingClassifier(random_state=42)

    return models


# =========================
# Run benchmark
# =========================
def main():
    df = load_data(CSV_PATH)
    df["critical"] = build_target(df)

    train_df, test_df = time_split(df, train_frac=0.8)

    # Keep a validation set for threshold selection (from train only)
    train_df, val_df = train_test_split(
        train_df, test_size=0.2, random_state=42, stratify=train_df["critical"]
    )

    preprocessor = make_preprocessor(train_df, FEATURES)

    models = get_models()

    X_train = train_df[FEATURES]
    y_train = train_df["critical"].values
    X_val = val_df[FEATURES]
    y_val = val_df["critical"].values
    X_test = test_df[FEATURES]
    y_test = test_df["critical"].values

    summary_rows = []

    for name, clf in models.items():
        print(f"\n=== Training: {name} ===")

        pipe = Pipeline([
            ("prep", preprocessor),
            ("model", clf)
        ])

        pipe.fit(X_train, y_train)

        # Probability predictions (required for ROC/PR)
        proba_val = pipe.predict_proba(X_val)[:, 1]
        proba_test = pipe.predict_proba(X_test)[:, 1]

        # Metrics
        val_pr_auc = average_precision_score(y_val, proba_val)
        test_pr_auc = average_precision_score(y_test, proba_test)
        test_roc_auc = roc_auc_score(y_test, proba_test)

        best_t, best_f2 = pick_best_threshold(y_val, proba_val, beta=2.0)
        pred_test = (proba_test >= best_t).astype(int)

        cm = confusion_matrix(y_test, pred_test)
        report = classification_report(y_test, pred_test, digits=4)

        # Save artifacts
        with open(os.path.join(OUT_DIR, f"report_{name}.txt"), "w", encoding="utf-8") as f:
            f.write(report)
            f.write("\n\nConfusion Matrix:\n")
            f.write(str(cm))
            f.write(f"\n\nBest threshold (val, F2): {best_t} (F2={best_f2:.4f})\n")
            f.write(f"Val PR-AUC: {val_pr_auc:.6f}\n")
            f.write(f"Test PR-AUC: {test_pr_auc:.6f}\n")
            f.write(f"Test ROC-AUC: {test_roc_auc:.6f}\n")

        plot_roc_pr(y_test, proba_test, name)

        summary_rows.append({
            "model": name,
            "val_pr_auc": val_pr_auc,
            "test_pr_auc": test_pr_auc,
            "test_roc_auc": test_roc_auc,
            "best_threshold": best_t,
            "val_f2": best_f2,
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        })

        # Save model pipeline
        joblib_path = os.path.join(OUT_DIR, f"model_{name}.joblib")
        try:
            import joblib
            joblib.dump(pipe, joblib_path)
        except Exception:
            pass

        print(f"Saved: reports + ROC/PR plots for {name}")

    leaderboard = pd.DataFrame(summary_rows).sort_values(
        ["test_pr_auc", "val_pr_auc"], ascending=False
    ).reset_index(drop=True)

    leaderboard_path = os.path.join(OUT_DIR, "leaderboard.csv")
    leaderboard.to_csv(leaderboard_path, index=False)

    print("\n✅ Leaderboard saved to:", leaderboard_path)
    print(leaderboard)


if __name__ == "__main__":
    main()
