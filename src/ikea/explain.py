"""Fit the winner, score test, and write test rows plus per-feature SHAP values."""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

from ikea.cv import WINNER_PARAMS, _prepare_xy, fit_all
from ikea.experiments import feature_sets, load_test, load_train
from ikea.features import engineer_features
from ikea.paths import MODEL_PATH, RESULTS_DIR, TEST_SHAP_CSV


SHAP_PREFIX = "shap__"


def _get_or_fit_model(
    train: pd.DataFrame, features: list[str]
) -> tuple[CatBoostRegressor, list[str]]:
    X, y, cats = _prepare_xy(train, features)
    if MODEL_PATH.exists():
        print(f"Loading model from {MODEL_PATH}", flush=True)
        model = CatBoostRegressor()
        model.load_model(str(MODEL_PATH))
        if list(model.feature_names_) != features:
            print("Saved model features differ; refitting.", flush=True)
        else:
            return model, cats
    print("Fitting full_engineered on all labeled rows...", flush=True)
    model, cats = fit_all(train, features, params=WINNER_PARAMS)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model.save_model(str(MODEL_PATH))
    print(f"saved {MODEL_PATH}", flush=True)
    return model, cats


def main() -> None:
    features = feature_sets()["full_engineered"]["features"]
    train = engineer_features(load_train())
    raw_test = load_test()
    test = engineer_features(raw_test)
    model, cats = _get_or_fit_model(train, features)

    X_test, _, _ = _prepare_xy(test.assign(ease=np.nan), features)
    pool = Pool(X_test, cat_features=cats)
    raw_pred = model.predict(pool)
    clipped = np.clip(raw_pred, 1.0, 5.0)

    print(f"Computing SHAP on {len(X_test)} test rows...", flush=True)
    shap_mat = model.get_feature_importance(type="ShapValues", data=pool)
    base = shap_mat[:, -1]
    contrib = shap_mat[:, :-1]
    recon = contrib.sum(axis=1) + base
    max_err = float(np.max(np.abs(recon - raw_pred)))
    print(f"SHAP reconstruction max |error| vs raw pred: {max_err:.6g}", flush=True)

    out = raw_test.copy()
    out["id"] = out["id"].astype(str)
    for col in features:
        if col not in out.columns:
            out[col] = test[col].to_numpy()
    out["prediction_raw"] = raw_pred
    out["prediction"] = clipped
    out["base_value"] = base
    shap_df = pd.DataFrame(
        contrib, columns=[f"{SHAP_PREFIX}{c}" for c in features], index=out.index
    )
    out = pd.concat([out, shap_df], axis=1)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(TEST_SHAP_CSV, index=False)
    print(f"wrote {TEST_SHAP_CSV}  rows={len(out)} cols={out.shape[1]}", flush=True)

    from ikea.paths import SUBMISSION_DIR

    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    sub_path = SUBMISSION_DIR / "robert_robison.csv"
    pd.DataFrame({"id": out["id"], "ease": out["prediction"]}).to_csv(sub_path, index=False)
    print(f"wrote {sub_path}", flush=True)


if __name__ == "__main__":
    main()
