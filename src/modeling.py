"""Model factories, generic OOF cross-validation, and MLflow logging."""
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import lightgbm as lgb
import joblib
import mlflow
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import N_FOLDS, RANDOM_SEED
from src.metrics import find_best_threshold


class ProbabilisticClassifier(Protocol):
    def fit(self, X: Any, y: Any, **kwargs: Any) -> Any: ...
    def predict_proba(self, X: Any) -> np.ndarray: ...


class InsuranceBundleModel(mlflow.pyfunc.PythonModel):
    def __init__(self, features, categories, threshold, weights, artifact_keys):
        self.features = list(features)
        self.categories = categories
        self.threshold = float(threshold)
        self.weights = {k: float(v) for k, v in weights.items()}
        self.artifact_keys = list(artifact_keys)

    def load_context(self, context):
        self.bundles = {}
        for key in self.artifact_keys:
            raw = joblib.load(context.artifacts[key])
            self.bundles[key] = list(raw["models"]) if isinstance(raw, dict) else list(raw)

    @staticmethod
    def _predict_bundles(model_input, bundles, features, categories, weights, threshold, return_proba=False):
        df = (
            model_input[features].copy()
            if isinstance(model_input, pd.DataFrame)
            else pd.DataFrame(model_input)[features]
        )
        for col, cats in categories.items():
            df[col] = df[col].astype(str).astype(pd.CategoricalDtype(categories=cats))

        probs = np.zeros(len(df), dtype=np.float64)
        for key, models in bundles.items():
            probs += float(weights[key]) * np.mean([m.predict_proba(df)[:, 1] for m in models], axis=0)

        probs = probs.astype(np.float32)
        if return_proba:
            return probs
        return (probs >= float(threshold)).astype(np.int32)

    def predict(self, model_input, params=None):
        return self._predict_bundles(
            model_input=model_input,
            bundles=self.bundles,
            features=self.features,
            categories=self.categories,
            weights=self.weights,
            threshold=self.threshold,
            return_proba=bool((params or {}).get("return_proba", False)),
        )

FitParams = dict[str, Any] | Callable[[Any, Any], dict[str, Any]] | None


def _take(data: Any, idx: np.ndarray) -> Any:
    """Index rows uniformly for pandas and numpy containers."""
    return data.iloc[idx] if hasattr(data, "iloc") else data[idx]


def cast_categories(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame | None,
    cat_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Cast categorical columns to a shared pandas CategoricalDtype for LGBM/XGB."""
    if not cat_cols:
        return train_df, test_df
    tr = train_df.copy()
    te = test_df.copy() if test_df is not None else None
    for col in cat_cols:
        cats = pd.Index(tr[col].astype(str).unique())
        if te is not None:
            cats = cats.union(pd.Index(te[col].astype(str).unique()))
        dtype = pd.CategoricalDtype(categories=cats)
        tr[col] = tr[col].astype(str).astype(dtype)
        if te is not None:
            te[col] = te[col].astype(str).astype(dtype)
    return tr, te


def get_catboost_model(**kwargs: Any) -> ProbabilisticClassifier:
    """Return a configured CatBoostClassifier."""
    default_params: dict[str, Any] = {
        "iterations": 1000,
        "learning_rate": 0.05,
        "depth": 6,
        "auto_class_weights": "Balanced",
        "eval_metric": "F1",
        "random_seed": RANDOM_SEED,
        "thread_count": -1,
        "verbose": 0,
    }
    default_params.update(kwargs)
    return CatBoostClassifier(**default_params)


def get_lgbm_model(**kwargs: Any) -> ProbabilisticClassifier:
    """Return a configured LGBMClassifier."""
    default_params: dict[str, Any] = {
        "n_estimators": 1500,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 100,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "random_state": RANDOM_SEED,
        "n_jobs": -1,
        "verbose": -1,
    }
    default_params.update(kwargs)
    return lgb.LGBMClassifier(**default_params)


def get_xgb_model(**kwargs: Any) -> ProbabilisticClassifier:
    """Return a configured XGBClassifier using histogram tree method."""
    default_params: dict[str, Any] = {
        "n_estimators": 1500,
        "learning_rate": 0.05,
        "max_depth": 7,
        "min_child_weight": 50,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "tree_method": "hist",
        "eval_metric": "logloss",
        "early_stopping_rounds": 50,
        "random_state": RANDOM_SEED,
        "n_jobs": -1,
    }
    default_params.update(kwargs)
    return xgb.XGBClassifier(**default_params)


def get_logreg_model(**kwargs: Any) -> ProbabilisticClassifier:
    """Return a Pipeline with StandardScaler and LogisticRegression."""
    default_params: dict[str, Any] = {
        "class_weight": "balanced",
        "max_iter": 500,
        "random_state": RANDOM_SEED,
    }
    default_params.update(kwargs)
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(**default_params)),
    ])


def get_rf_model(**kwargs: Any) -> ProbabilisticClassifier:
    """Return a RandomForestClassifier constrained for large datasets."""
    default_params: dict[str, Any] = {
        "n_estimators": 100,
        "max_depth": 12,
        "min_samples_leaf": 50,
        "max_samples": 0.2,
        "class_weight": "balanced_subsample",
        "n_jobs": -1,
        "random_state": RANDOM_SEED,
    }
    default_params.update(kwargs)
    return RandomForestClassifier(**default_params)


def evaluate_cv(
    X: pd.DataFrame,
    y: pd.Series,
    model_fn: Callable[[], ProbabilisticClassifier],
    fit_params: FitParams = None,
    test_X: pd.DataFrame | None = None,
    n_folds: int = N_FOLDS,
    random_state: int = RANDOM_SEED,
    return_models: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run StratifiedKFold CV, collect OOF (and optional test) probabilities, and optimize F1 threshold."""
    oof_probs = np.zeros(len(y), dtype=np.float32)
    test_probs = np.zeros(len(test_X), dtype=np.float32) if test_X is not None else None
    fold_scores: list[float] = []
    models: list[ProbabilisticClassifier] = []
    t0 = time.perf_counter()

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        t_fold = time.perf_counter()
        X_tr, X_val = _take(X, train_idx), _take(X, val_idx)
        y_tr, y_val = _take(y, train_idx), _take(y, val_idx)

        model = model_fn()
        params = fit_params(X_val, y_val) if callable(fit_params) else (fit_params or {})
        model.fit(X_tr, y_tr, **params)

        probs = model.predict_proba(X_val)[:, 1]
        oof_probs[val_idx] = probs

        if test_X is not None and test_probs is not None:
            test_probs += model.predict_proba(test_X)[:, 1].astype(np.float32) / n_folds

        if return_models:
            models.append(model)

        fold_thr, fold_f1 = find_best_threshold(y_val, probs)
        fold_scores.append(fold_f1)
        if verbose:
            dt = time.perf_counter() - t_fold
            print(f"Fold {fold}/{n_folds} | F1={fold_f1:.4f} (thr={fold_thr:.3f}) | {dt:.1f}s", flush=True)

    best_threshold, oof_f1 = find_best_threshold(y, oof_probs)
    roc_auc = float(roc_auc_score(y, oof_probs))
    elapsed = time.perf_counter() - t0

    if verbose:
        print(
            f"OOF F1={oof_f1:.4f} (thr={best_threshold:.3f}) | "
            f"Folds={np.mean(fold_scores):.4f}+/-{np.std(fold_scores):.4f} | "
            f"ROC-AUC={roc_auc:.4f} | total {elapsed:.1f}s",
            flush=True,
        )

    result: dict[str, Any] = {
        "oof_f1": oof_f1,
        "best_threshold": best_threshold,
        "fold_f1_mean": float(np.mean(fold_scores)),
        "fold_f1_std": float(np.std(fold_scores)),
        "roc_auc": roc_auc,
        "fold_scores": fold_scores,
        "oof_probs": oof_probs,
        "elapsed_sec": elapsed,
    }
    if test_probs is not None:
        result["test_probs"] = test_probs
    if return_models:
        result["models"] = models
    return result


def log_cv_to_mlflow(
    run_name: str,
    params: dict[str, Any],
    cv_result: dict[str, Any],
    experiment_name: str = "vitmo-insurance",
    artifact_paths: list[str | Path] | None = None,
) -> None:
    """Log CV parameters, scalar metrics, and optional artifacts to MLflow."""
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(params)
        mlflow.log_metrics({
            "oof_f1": cv_result["oof_f1"],
            "best_threshold": cv_result["best_threshold"],
            "fold_f1_mean": cv_result["fold_f1_mean"],
            "fold_f1_std": cv_result["fold_f1_std"],
            "roc_auc": cv_result["roc_auc"],
            "elapsed_sec": cv_result["elapsed_sec"],
        })
        for path in artifact_paths or []:
            mlflow.log_artifact(str(path))
