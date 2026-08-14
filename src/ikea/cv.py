"""5-fold CatBoost MAE with nested early-stopping split."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler

from ikea.features import cat_columns_in

BLOCK_A = ["steps", "kinds", "parts", "score", "est_min"]
BLOCK_B = ["manuals", "pages"]

DEFAULT_PARAMS: dict = {
    "loss_function": "MAE",
    "eval_metric": "MAE",
    "iterations": 800,
    "learning_rate": 0.12,
    "depth": 6,
    "l2_leaf_reg": 3,
    "random_seed": 42,
    "thread_count": os.cpu_count() or 8,
    "verbose": 0,
    "allow_writing_files": False,
}


@dataclass
class CVResult:
    mean_mae: float
    std_mae: float
    fold_maes: list[float]
    fold_best_iters: list[int]
    importance: pd.Series | None = None
    extra: dict = field(default_factory=dict)


def _prepare_xy(
    df: pd.DataFrame, features: list[str]
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    cols = list(features)
    X = df[cols].copy()
    y = df["ease"].astype(float)
    cats = cat_columns_in(cols)
    for c in cats:
        X[c] = X[c].astype("string").fillna("__missing__")
    return X, y, cats


def _apply_pca_blocks(
    X_fit: pd.DataFrame,
    X_es: pd.DataFrame,
    X_val: pd.DataFrame,
    n_a: int = 2,
    n_b: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    def transform(
        fit: pd.DataFrame, *others: pd.DataFrame, cols: list[str], prefix: str, n: int
    ) -> tuple[pd.DataFrame, ...]:
        present = [c for c in cols if c in fit.columns]
        if len(present) < 2:
            return (fit, *others)
        scaler = StandardScaler()
        pca = PCA(n_components=min(n, len(present)), random_state=42)
        fit_p = pca.fit_transform(scaler.fit_transform(fit[present].fillna(0)))
        pcs = [f"{prefix}{i + 1}" for i in range(fit_p.shape[1])]
        out_fit = fit.drop(columns=present)
        out_fit[pcs] = fit_p
        outs = [out_fit]
        for part in others:
            p = pca.transform(scaler.transform(part[present].fillna(0)))
            dropped = part.drop(columns=present)
            dropped[pcs] = p
            outs.append(dropped)
        return tuple(outs)

    X_fit, X_es, X_val = transform(X_fit, X_es, X_val, cols=BLOCK_A, prefix="pc_a", n=n_a)
    X_fit, X_es, X_val = transform(X_fit, X_es, X_val, cols=BLOCK_B, prefix="pc_b", n=n_b)
    return X_fit, X_es, X_val


def run_cv(
    df: pd.DataFrame,
    features: list[str],
    params: dict | None = None,
    n_splits: int = 5,
    es_frac: float = 0.15,
    clip: bool = True,
    seed: int = 42,
    pca_blocks: bool = False,
    collect_importance: bool = False,
) -> CVResult:
    X, y, cats = _prepare_xy(df, features)
    cfg = {**DEFAULT_PARAMS, **(params or {})}
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_maes: list[float] = []
    fold_iters: list[int] = []
    imp_rows: list[pd.Series] = []

    for fold_i, (tr_idx, va_idx) in enumerate(kf.split(X)):
        X_tr, X_val = X.iloc[tr_idx].copy(), X.iloc[va_idx].copy()
        y_tr, y_val = y.iloc[tr_idx], y.iloc[va_idx]
        X_fit, X_es, y_fit, y_es = train_test_split(
            X_tr, y_tr, test_size=es_frac, random_state=seed + fold_i
        )
        if pca_blocks:
            X_fit, X_es, X_val = _apply_pca_blocks(X_fit, X_es, X_val)
            cats_fold = [c for c in cats if c in X_fit.columns]
        else:
            cats_fold = cats

        model = CatBoostRegressor(**cfg)
        model.fit(
            X_fit,
            y_fit,
            eval_set=(X_es, y_es),
            cat_features=cats_fold,
            early_stopping_rounds=40,
            use_best_model=True,
            verbose=False,
        )
        pred = model.predict(X_val)
        if clip:
            pred = np.clip(pred, 1.0, 5.0)
        fold_maes.append(float(mean_absolute_error(y_val, pred)))
        fold_iters.append(int(model.get_best_iteration() or cfg["iterations"]))
        if collect_importance:
            imp_rows.append(
                pd.Series(
                    model.get_feature_importance(),
                    index=X_fit.columns,
                    name=f"fold{fold_i}",
                )
            )

    importance = None
    if imp_rows:
        importance = pd.concat(imp_rows, axis=1).mean(axis=1).sort_values(ascending=False)

    return CVResult(
        mean_mae=float(np.mean(fold_maes)),
        std_mae=float(np.std(fold_maes, ddof=1) if len(fold_maes) > 1 else 0.0),
        fold_maes=fold_maes,
        fold_best_iters=fold_iters,
        importance=importance,
    )


def fit_full(
    df: pd.DataFrame,
    features: list[str],
    params: dict | None = None,
    es_frac: float = 0.15,
    seed: int = 42,
) -> tuple[CatBoostRegressor, list[str]]:
    """Train on all labeled rows with an inner ES split (for SHAP / submission)."""
    X, y, cats = _prepare_xy(df, features)
    cfg = {**DEFAULT_PARAMS, **(params or {})}
    X_fit, X_es, y_fit, y_es = train_test_split(
        X, y, test_size=es_frac, random_state=seed
    )
    model = CatBoostRegressor(**cfg)
    model.fit(
        X_fit,
        y_fit,
        eval_set=(X_es, y_es),
        cat_features=cats,
        early_stopping_rounds=40,
        use_best_model=True,
        verbose=False,
    )
    return model, cats


WINNER_PARAMS: dict = {
    "depth": 8,
    "learning_rate": 0.08,
    "l2_leaf_reg": 3,
    "iterations": 800,
}


def fit_with_holdout(
    df: pd.DataFrame,
    features: list[str],
    params: dict | None = None,
    hold_frac: float = 0.15,
    es_frac: float = 0.15,
    seed: int = 42,
) -> tuple[CatBoostRegressor, pd.DataFrame, pd.Series, list[str]]:
    """Fit on train with nested ES; return a holdout never used for fit or stopping."""
    X, y, cats = _prepare_xy(df, features)
    X_tr, X_hold, y_tr, y_hold = train_test_split(
        X, y, test_size=hold_frac, random_state=seed
    )
    X_fit, X_es, y_fit, y_es = train_test_split(
        X_tr, y_tr, test_size=es_frac, random_state=seed + 1
    )
    cfg = {**DEFAULT_PARAMS, **(params or {})}
    model = CatBoostRegressor(**cfg)
    model.fit(
        X_fit,
        y_fit,
        eval_set=(X_es, y_es),
        cat_features=cats,
        early_stopping_rounds=40,
        use_best_model=True,
        verbose=False,
    )
    return model, X_hold, y_hold, cats


def fit_all(
    df: pd.DataFrame,
    features: list[str],
    params: dict | None = None,
) -> tuple[CatBoostRegressor, list[str]]:
    """Train on every labeled row (no holdout). Use CV-tuned iteration count."""
    X, y, cats = _prepare_xy(df, features)
    cfg = {**DEFAULT_PARAMS, **(params or {})}
    model = CatBoostRegressor(**cfg)
    model.fit(X, y, cat_features=cats, verbose=False)
    return model, cats


def permutation_importance_mae(
    model: CatBoostRegressor,
    X: pd.DataFrame,
    y: pd.Series,
    n_repeats: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """sklearn permutation importance; scoring is MAE increase when a column is shuffled."""
    from sklearn.inspection import permutation_importance

    result = permutation_importance(
        model,
        X,
        y,
        scoring="neg_mean_absolute_error",
        n_repeats=n_repeats,
        random_state=seed,
        n_jobs=1,
    )
    # neg_MAE: higher (less negative) is better. importance = drop in that score
    # = increase in MAE when permuted.
    out = pd.DataFrame(
        {
            "feature": X.columns,
            "mae_increase": result.importances_mean,
            "std": result.importances_std,
        }
    ).sort_values("mae_increase", ascending=False)
    out["rank"] = np.arange(1, len(out) + 1)
    out["drop_from_prev"] = out["mae_increase"].diff().abs()
    return out.reset_index(drop=True)


def shap_mean_abs(
    model: CatBoostRegressor,
    df: pd.DataFrame,
    features: list[str],
    cats: list[str],
    sample: int = 2500,
    seed: int = 42,
) -> pd.Series:
    X, _, _ = _prepare_xy(df, features)
    if len(X) > sample:
        X = X.sample(sample, random_state=seed)
    pool = Pool(X, cat_features=cats)
    shap_vals = model.get_feature_importance(type="ShapValues", data=pool)
    mean_abs = np.abs(shap_vals[:, :-1]).mean(axis=0)
    return pd.Series(mean_abs, index=X.columns).sort_values(ascending=False)
