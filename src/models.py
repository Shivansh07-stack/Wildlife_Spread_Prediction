"""
Wildfire Spread — Model Training & Evaluation
==============================================
Trains, compares, and evaluates three gradient-based ensemble models:
  1. Random Forest (sklearn)
  2. XGBoost
  3. LightGBM

For each model the module reports:
  • 5-fold stratified cross-validation (AUC-ROC, F1, Accuracy)
  • Test-set evaluation with classification report
  • Feature importance rankings
  • Confusion matrix
  • ROC and Precision-Recall curves (returned as data, plotted in visualization.py)
"""

import warnings
import time
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (StratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score,
                             precision_score, recall_score,
                             confusion_matrix, classification_report,
                             roc_curve, precision_recall_curve,
                             average_precision_score)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Model Configurations
# ---------------------------------------------------------------------------
RF_PARAMS = dict(
    n_estimators=300,
    max_depth=18,
    min_samples_leaf=4,
    min_samples_split=8,
    max_features="sqrt",
    class_weight="balanced",
    n_jobs=-1,
    random_state=42,
)

XGB_PARAMS = dict(
    n_estimators=400,
    max_depth=7,
    learning_rate=0.08,
    subsample=0.85,
    colsample_bytree=0.80,
    min_child_weight=4,
    gamma=0.1,
    reg_alpha=0.05,
    reg_lambda=1.5,
    scale_pos_weight=1.5,   # handles mild class imbalance
    use_label_encoder=False,
    eval_metric="logloss",
    verbosity=0,
    random_state=42,
    n_jobs=-1,
)

LGB_PARAMS = dict(
    n_estimators=400,
    max_depth=8,
    learning_rate=0.07,
    num_leaves=64,
    subsample=0.85,
    colsample_bytree=0.80,
    min_child_samples=20,
    reg_alpha=0.05,
    reg_lambda=1.5,
    class_weight="balanced",
    verbosity=-1,
    random_state=42,
    n_jobs=-1,
)


# ---------------------------------------------------------------------------
# Core Training Helper
# ---------------------------------------------------------------------------
class WildfireModel:
    """Wrapper around a sklearn-compatible classifier with evaluation utilities."""

    def __init__(self, name: str, model):
        self.name  = name
        self.model = model
        self.cv_results_   = None
        self.test_metrics_ = None
        self.feature_importances_ = None

    # ------------------------------------------------------------------
    def cross_validate_model(self, X: pd.DataFrame, y: pd.Series,
                              n_splits: int = 5) -> dict:
        """Run stratified k-fold cross-validation."""
        print(f"  [CV] {self.name} — {n_splits}-fold stratified CV …", end=" ", flush=True)
        t0 = time.time()
        cv  = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        res = cross_validate(
            self.model, X, y, cv=cv,
            scoring=["roc_auc", "f1", "accuracy", "precision", "recall"],
            n_jobs=-1,
        )
        elapsed = time.time() - t0
        summary = {
            "auc_mean":       res["test_roc_auc"].mean(),
            "auc_std":        res["test_roc_auc"].std(),
            "f1_mean":        res["test_f1"].mean(),
            "f1_std":         res["test_f1"].std(),
            "acc_mean":       res["test_accuracy"].mean(),
            "acc_std":        res["test_accuracy"].std(),
            "prec_mean":      res["test_precision"].mean(),
            "recall_mean":    res["test_recall"].mean(),
            "fit_time_sec":   res["fit_time"].sum(),
        }
        self.cv_results_ = summary
        print(f"AUC {summary['auc_mean']:.4f} ± {summary['auc_std']:.4f} | "
              f"F1 {summary['f1_mean']:.4f} | ({elapsed:.1f}s)")
        return summary

    # ------------------------------------------------------------------
    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        print(f"  [Fit] Training {self.name} on {len(X_train):,} samples …", end=" ", flush=True)
        t0 = time.time()
        self.model.fit(X_train, y_train)
        print(f"done ({time.time()-t0:.1f}s)")

    # ------------------------------------------------------------------
    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
        """Full test-set evaluation."""
        y_pred  = self.model.predict(X_test)
        y_proba = self.model.predict_proba(X_test)[:, 1]

        fpr, tpr, thresholds = roc_curve(y_test, y_proba)
        prec, rec, _         = precision_recall_curve(y_test, y_proba)

        metrics = {
            "accuracy":   accuracy_score(y_test, y_pred),
            "auc_roc":    roc_auc_score(y_test, y_proba),
            "f1":         f1_score(y_test, y_pred),
            "precision":  precision_score(y_test, y_pred),
            "recall":     recall_score(y_test, y_pred),
            "avg_precision": average_precision_score(y_test, y_proba),
            "confusion_matrix": confusion_matrix(y_test, y_pred),
            "classification_report": classification_report(y_test, y_pred,
                                                            target_names=["No Spread", "Spread"]),
            # Curve data for plotting
            "roc_fpr":    fpr,
            "roc_tpr":    tpr,
            "pr_prec":    prec,
            "pr_rec":     rec,
            "y_proba":    y_proba,
            "y_pred":     y_pred,
        }
        self.test_metrics_ = metrics
        return metrics

    # ------------------------------------------------------------------
    def get_feature_importance(self, feature_names: list, top_n: int = 20) -> pd.DataFrame:
        """Extract and rank feature importances."""
        if hasattr(self.model, "feature_importances_"):
            imp = self.model.feature_importances_
        else:
            print(f"  [WARN] {self.name} has no feature_importances_")
            return pd.DataFrame()

        fi = pd.DataFrame({
            "feature":    feature_names,
            "importance": imp,
            "model":      self.name,
        }).sort_values("importance", ascending=False).head(top_n)

        fi["importance_pct"] = fi["importance"] / fi["importance"].sum() * 100
        self.feature_importances_ = fi
        return fi

    # ------------------------------------------------------------------
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    # ------------------------------------------------------------------
    def save(self, path: str) -> None:
        joblib.dump(self.model, path)
        print(f"  [Save] {self.name} → {path}")

    @classmethod
    def load(cls, name: str, path: str) -> "WildfireModel":
        model = joblib.load(path)
        return cls(name, model)


# ---------------------------------------------------------------------------
# Ensemble / Stacker
# ---------------------------------------------------------------------------
class StackedEnsemble:
    """Simple probability averaging ensemble of WildfireModel instances."""

    def __init__(self, models: list, weights: list = None):
        self.models  = models
        self.weights = weights or [1.0 / len(models)] * len(models)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        probas = np.column_stack([
            m.predict_proba(X) * w
            for m, w in zip(self.models, self.weights)
        ])
        return probas.sum(axis=1)

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series,
                 threshold: float = 0.5) -> dict:
        y_proba = self.predict_proba(X_test)
        y_pred  = (y_proba >= threshold).astype(int)
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        prec, rec, _ = precision_recall_curve(y_test, y_proba)
        return {
            "accuracy":   accuracy_score(y_test, y_pred),
            "auc_roc":    roc_auc_score(y_test, y_proba),
            "f1":         f1_score(y_test, y_pred),
            "precision":  precision_score(y_test, y_pred),
            "recall":     recall_score(y_test, y_pred),
            "roc_fpr":    fpr,
            "roc_tpr":    tpr,
            "pr_prec":    prec,
            "pr_rec":     rec,
            "y_proba":    y_proba,
            "confusion_matrix": confusion_matrix(y_test, y_pred),
        }


# ---------------------------------------------------------------------------
# Main Training Pipeline
# ---------------------------------------------------------------------------
def build_and_evaluate_models(
    X: pd.DataFrame,
    y: pd.Series,
    feature_names: list,
    test_size: float = 0.20,
    save_dir: str = None,
) -> dict:
    """
    Full model training and evaluation pipeline.

    Returns
    -------
    dict with keys: 'models', 'results', 'X_test', 'y_test', 'ensemble'
    """
    print("\n" + "="*60)
    print("  WILDFIRE SPREAD — MODEL TRAINING PIPELINE")
    print("="*60)

    # ── Train / Test Split ─────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    print(f"\n[Split] Train: {len(X_train):,}  |  Test: {len(X_test):,}")
    print(f"[Split] Train positive rate: {y_train.mean():.2%}")
    print(f"[Split] Test  positive rate: {y_test.mean():.2%}")

    # ── Instantiate Models ─────────────────────────────────────────
    models = [
        WildfireModel("Random Forest",
                      RandomForestClassifier(**RF_PARAMS)),
        WildfireModel("XGBoost",
                      xgb.XGBClassifier(**XGB_PARAMS)),
        WildfireModel("LightGBM",
                      lgb.LGBMClassifier(**LGB_PARAMS)),
    ]

    results = {}

    # ── Cross-Validation ───────────────────────────────────────────
    print("\n[Phase 1] Cross-Validation")
    print("-" * 40)
    for m in models:
        m.cross_validate_model(X_train, y_train, n_splits=5)

    # ── Full Training ──────────────────────────────────────────────
    print("\n[Phase 2] Full Training on Train Set")
    print("-" * 40)
    for m in models:
        m.fit(X_train, y_train)

    # ── Test Evaluation ────────────────────────────────────────────
    print("\n[Phase 3] Test Set Evaluation")
    print("-" * 40)
    for m in models:
        metrics = m.evaluate(X_test, y_test)
        fi      = m.get_feature_importance(feature_names, top_n=25)
        results[m.name] = {
            "cv":      m.cv_results_,
            "test":    metrics,
            "feature_importance": fi,
        }
        print(f"\n  ── {m.name} ──")
        print(f"     Accuracy : {metrics['accuracy']:.4f}")
        print(f"     AUC-ROC  : {metrics['auc_roc']:.4f}")
        print(f"     F1 Score : {metrics['f1']:.4f}")
        print(f"     Precision: {metrics['precision']:.4f}")
        print(f"     Recall   : {metrics['recall']:.4f}")
        print(f"\n{metrics['classification_report']}")

    # ── Ensemble ───────────────────────────────────────────────────
    print("[Phase 4] Weighted Ensemble Evaluation")
    print("-" * 40)
    # Weight by CV AUC
    cv_aucs = [results[m.name]["cv"]["auc_mean"] for m in models]
    total   = sum(cv_aucs)
    weights = [a / total for a in cv_aucs]
    print(f"  Ensemble weights: " +
          " | ".join(f"{m.name}: {w:.3f}" for m, w in zip(models, weights)))
    ensemble = StackedEnsemble(models, weights=weights)
    ens_metrics = ensemble.evaluate(X_test, y_test)
    results["Ensemble"] = {"test": ens_metrics}
    print(f"  Ensemble AUC-ROC  : {ens_metrics['auc_roc']:.4f}")
    print(f"  Ensemble F1       : {ens_metrics['f1']:.4f}")
    print(f"  Ensemble Accuracy : {ens_metrics['accuracy']:.4f}")

    # ── Save Models ────────────────────────────────────────────────
    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        for m in models:
            m.save(str(Path(save_dir) / f"{m.name.lower().replace(' ', '_')}.pkl"))
        print(f"\n[Save] Models saved to {save_dir}")

    print("\n" + "="*60)
    print("  TRAINING COMPLETE")
    print("="*60)

    return {
        "models":    models,
        "results":   results,
        "X_train":   X_train,
        "X_test":    X_test,
        "y_train":   y_train,
        "y_test":    y_test,
        "ensemble":  ensemble,
        "weights":   weights,
    }


# ---------------------------------------------------------------------------
# Summary Table
# ---------------------------------------------------------------------------
def build_results_table(results: dict) -> pd.DataFrame:
    """Compile test metrics into a clean comparison DataFrame."""
    rows = []
    for model_name, res in results.items():
        row = {"Model": model_name}
        test = res.get("test", {})
        row["Accuracy"]  = f"{test.get('accuracy', 0):.4f}"
        row["AUC-ROC"]   = f"{test.get('auc_roc', 0):.4f}"
        row["F1 Score"]  = f"{test.get('f1', 0):.4f}"
        row["Precision"] = f"{test.get('precision', 0):.4f}"
        row["Recall"]    = f"{test.get('recall', 0):.4f}"
        # The Ensemble is a post-hoc weighted blend, not a single estimator,
        # so it is never run through k-fold cross-validation itself. Show
        # "N/A" explicitly here instead of leaving the key out — if some
        # rows have this key and others don't, pandas silently fills the
        # missing cells with NaN, which is confusing in the printed report.
        if "cv" in res:
            cv = res["cv"]
            row["CV AUC (mean±std)"] = (
                f"{cv.get('auc_mean', 0):.4f} ± {cv.get('auc_std', 0):.4f}"
            )
        else:
            row["CV AUC (mean±std)"] = "N/A (ensemble)"
        rows.append(row)
    return pd.DataFrame(rows).set_index("Model")
