"""Permutation importance on the depth-8 winner, then two smaller refits."""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import pandas as pd

from ikea.cv import WINNER_PARAMS, fit_with_holdout, permutation_importance_mae, run_cv
from ikea.experiments import append_result, feature_sets, load_train
from ikea.features import engineer_features
from ikea.paths import RESULTS_DIR


def _save_perm(table: pd.DataFrame, stem: str) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{stem}.csv"
    table.to_csv(path, index=False)
    print(f"wrote {path}", flush=True)
    fig, ax = plt.subplots(figsize=(8, max(4, 0.28 * len(table))))
    ax.barh(table["feature"].iloc[::-1], table["mae_increase"].iloc[::-1], color="steelblue")
    ax.set_xlabel("MAE increase when permuted (holdout)")
    ax.set_title(stem)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"{stem}.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def _print_table(table: pd.DataFrame, n: int = 40) -> None:
    show = table.head(n).copy()
    show["mae_increase"] = show["mae_increase"].map(lambda x: f"{x:.6f}")
    show["std"] = show["std"].map(lambda x: f"{x:.6f}")
    print(show.to_string(index=False), flush=True)
    print("\nLargest consecutive drops (rank, feature, drop):", flush=True)
    drops = table.dropna(subset=["drop_from_prev"]).nlargest(8, "drop_from_prev")
    for _, row in drops.iterrows():
        print(
            f"  after rank {int(row['rank']) - 1:>2d} ({row['feature']}): "
            f"drop={row['drop_from_prev']:.6f}  value={row['mae_increase']:.6f}",
            flush=True,
        )


def _cv_and_log(df: pd.DataFrame, name: str, features: list[str], notes: str) -> None:
    result = run_cv(df, features, params=WINNER_PARAMS, collect_importance=False)
    from datetime import datetime, timezone

    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "name": name,
        "mean_mae": result.mean_mae,
        "std_mae": result.std_mae,
        "n_features": len(features),
        "fold_maes": json.dumps(result.fold_maes),
        "mean_best_iter": float(pd.Series(result.fold_best_iters).mean()),
        "clip": True,
        "pca_blocks": False,
        "params": json.dumps(WINNER_PARAMS),
        "features": json.dumps(features),
        "notes": notes,
    }
    append_result(row)
    print(
        f"{name:24s}  MAE {result.mean_mae:.5f} ± {result.std_mae:.5f}  n={len(features)}",
        flush=True,
    )


def perm_on_features(
    df: pd.DataFrame, features: list[str], stem: str
) -> pd.DataFrame:
    print(f"Fitting {stem} (depth=8, lr=0.08) for permutation importance...", flush=True)
    model, X_hold, y_hold, _ = fit_with_holdout(df, features, params=WINNER_PARAMS)
    print(f"Holdout n={len(X_hold)}; permuting {len(features)} features x 10...", flush=True)
    table = permutation_importance_mae(model, X_hold, y_hold, n_repeats=10)
    _save_perm(table, stem)
    _print_table(table)
    return table


MEDIUM_N = 12  # after the 0.007–0.010 plateau (ranks 5–12); next is a long tail


def _top_n(path_stem: str, n: int) -> list[str]:
    table = pd.read_csv(RESULTS_DIR / f"{path_stem}.csv")
    return table.sort_values("mae_increase", ascending=False)["feature"].head(n).tolist()


def run_subset(name: str, features: list[str], perm_stem: str, notes: str) -> pd.DataFrame:
    df = engineer_features(load_train())
    print(f"=== 5-fold CV: {name} ({len(features)} features) ===", flush=True)
    _cv_and_log(df, name, features, notes)
    return perm_on_features(df, features, perm_stem)


def main_medium() -> pd.DataFrame:
    feats = _top_n("perm_full_engineered_d8", MEDIUM_N)
    print("medium features:", feats, flush=True)
    return run_subset(
        "perm_medium_top12",
        feats,
        "perm_medium_top12",
        "Top 12 by permutation importance on depth-8 full_engineered; "
        "cut after the 0.007+ plateau (price_per_part), before the long tail",
    )


def main_small(n: int) -> pd.DataFrame:
    feats = _top_n("perm_medium_top12", n)
    print(f"small n={n} features:", feats, flush=True)
    return run_subset(
        f"perm_small_top{n}",
        feats,
        f"perm_small_top{n}",
        f"Top {n} by permutation importance on the medium (top-12) model",
    )


if __name__ == "__main__":
    import sys

    cmd = sys.argv[1] if len(sys.argv) > 1 else "full"
    if cmd == "full":
        main_full()
    elif cmd == "medium":
        main_medium()
    elif cmd == "small":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 4
        main_small(n)
    else:
        raise SystemExit(f"unknown command {cmd}")

