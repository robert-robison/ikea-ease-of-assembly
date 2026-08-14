"""Fit the 69-column winner on all labeled train rows and write a test submission."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ikea.cv import WINNER_PARAMS, _prepare_xy, fit_all
from ikea.experiments import feature_sets, load_test, load_train
from ikea.features import engineer_features
from ikea.paths import SUBMISSION_DIR


def main(filename: str = "robert_robison.csv") -> None:
    features = feature_sets()["full_engineered"]["features"]
    train = engineer_features(load_train())
    test = engineer_features(load_test())
    missing = [c for c in features if c not in test.columns]
    if missing:
        raise KeyError(f"test missing engineered columns: {missing}")

    print(
        f"Fitting full_engineered n={len(features)} on {len(train)} labeled rows "
        f"(depth={WINNER_PARAMS['depth']}, lr={WINNER_PARAMS['learning_rate']}, "
        f"iterations={WINNER_PARAMS['iterations']})...",
        flush=True,
    )
    model, cats = fit_all(train, features, params=WINNER_PARAMS)
    X_test, _, _ = _prepare_xy(test.assign(ease=np.nan), features)
    pred = np.clip(model.predict(X_test), 1.0, 5.0)

    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame({"id": test["id"].astype(str), "ease": pred})
    path = SUBMISSION_DIR / filename
    out.to_csv(path, index=False)
    print(
        f"wrote {path}  rows={len(out)}  "
        f"ease mean={out['ease'].mean():.4f} min={out['ease'].min():.4f} "
        f"max={out['ease'].max():.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
