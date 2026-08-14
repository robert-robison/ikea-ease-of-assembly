"""Named feature-set experiments and result logging."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd

from ikea.cv import fit_full, run_cv, shap_mean_abs
from ikea.features import FEATURE_GROUPS
from ikea.paths import RESULTS_DIR, TEST_CSV, TRAIN_CSV


def load_train() -> pd.DataFrame:
    df = pd.read_csv(TRAIN_CSV)
    return df.loc[df["ease"].notna()].copy()


def load_test() -> pd.DataFrame:
    return pd.read_csv(TEST_CSV)


def _union(*groups: str) -> list[str]:
    seen: list[str] = []
    for g in groups:
        for col in FEATURE_GROUPS[g]:
            if col not in seen:
                seen.append(col)
    return seen


def _dedupe(cols: list[str]) -> list[str]:
    seen: list[str] = []
    for col in cols:
        if col not in seen:
            seen.append(col)
    return seen


def feature_sets() -> dict[str, dict]:
    """Named theories. Values: features, notes, optional pca_blocks / clip / params."""
    base = _union("baseline_num", "baseline_cat")
    no_score = [c for c in base if c != "score"]
    ratios = FEATURE_GROUPS["ratios"]
    name = FEATURE_GROUPS["name_struct"]
    idm = FEATURE_GROUPS["id_manual"]
    meta = FEATURE_GROUPS["meta"]
    sparse_raw = ["est_min", "price", "manuals", "top", "type"]

    return {
        "baseline_raw": {
            "features": base,
            "notes": "Raw numerics + top/type; drop sub/analyzed/text/id",
        },
        "baseline_raw_noclip": {
            "features": base,
            "clip": False,
            "notes": "Same as baseline_raw without clipping preds to [1, 5]",
        },
        "baseline_plus_meta": {
            "features": base + meta,
            "notes": "Baseline + ease_est + ease_n",
        },
        "ortho_ratios": {
            "features": no_score + ratios,
            "notes": "Baseline without score + orthogonalizing ratios",
        },
        "name_struct": {
            "features": no_score + name,
            "notes": "Baseline without score + structured name extracts",
        },
        "id_manual_struct": {
            "features": no_score + idm,
            "notes": "Baseline without score + id/url/manual_ids extracts",
        },
        "full_engineered": {
            "features": _dedupe(no_score + ratios + name + idm + meta),
            "notes": "Union of ratios, name, id/manual, meta; score dropped",
        },
        "sparse_ortho": {
            "features": _dedupe(sparse_raw + ratios + name + ["id_is_combo"]),
            "notes": "One size proxy + ratios + name + combo flag; drop collinear raw",
        },
        "pca_blocks": {
            "features": ["price", "top", "type", *BLOCK_KEEP],
            "pca_blocks": True,
            "notes": "PCA of complexity + docs blocks in-fold; alternative to ratios",
        },
        "ablation_no_ratios": {
            "features": no_score + name + idm + meta,
            "notes": "full_engineered minus ratio group",
        },
        "ablation_no_name": {
            "features": no_score + ratios + idm + meta,
            "notes": "full_engineered minus name extracts",
        },
        "ablation_no_id_manual": {
            "features": no_score + ratios + name + meta,
            "notes": "full_engineered minus id/url/manual extracts",
        },
        "ablation_no_meta": {
            "features": no_score + ratios + name + idm,
            "notes": "full_engineered minus ease_n/ease_est",
        },
    }


# Columns PCA will replace; must be present so the transformer can drop them.
BLOCK_KEEP = ["steps", "kinds", "parts", "score", "est_min", "manuals", "pages"]


def results_path():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR / "feature_set_cv.csv"


def append_result(row: dict) -> None:
    path = results_path()
    rec = pd.DataFrame([row])
    if path.exists():
        rec.to_csv(path, mode="a", header=False, index=False)
    else:
        rec.to_csv(path, index=False)


def run_named(
    df: pd.DataFrame,
    name: str,
    spec: dict,
    collect_importance: bool = False,
) -> dict:
    path = results_path()
    if path.exists() and name in set(pd.read_csv(path)["name"].astype(str)):
        print(f"skip already done: {name}", flush=True)
        return {"row": {"name": name}, "result": None}
    features: list[str] = spec["features"]
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise KeyError(f"{name}: missing columns {missing}")
    result = run_cv(
        df,
        features,
        params=spec.get("params"),
        clip=spec.get("clip", True),
        pca_blocks=spec.get("pca_blocks", False),
        collect_importance=collect_importance,
    )
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "name": name,
        "mean_mae": result.mean_mae,
        "std_mae": result.std_mae,
        "n_features": len(features) if not spec.get("pca_blocks") else None,
        "fold_maes": json.dumps(result.fold_maes),
        "mean_best_iter": float(pd.Series(result.fold_best_iters).mean()),
        "clip": spec.get("clip", True),
        "pca_blocks": spec.get("pca_blocks", False),
        "params": json.dumps(spec.get("params") or {}),
        "features": json.dumps(features),
        "notes": spec.get("notes", ""),
    }
    append_result(row)
    print(
        f"{name:24s}  MAE {result.mean_mae:.5f} ± {result.std_mae:.5f}  "
        f"n={len(features)}  iters~{row['mean_best_iter']:.0f}",
        flush=True,
    )
    if result.importance is not None:
        imp_path = RESULTS_DIR / f"importance_{name}.csv"
        result.importance.rename("importance").to_csv(imp_path, header=True)
    return {"row": row, "result": result}


def run_feature_set_loop(df: pd.DataFrame, names: list[str] | None = None) -> pd.DataFrame:
    specs = feature_sets()
    chosen = names or list(specs)
    done: set[str] = set()
    path = results_path()
    if path.exists():
        done = set(pd.read_csv(path)["name"].astype(str))
    for name in chosen:
        if name in done:
            print(f"skip already done: {name}", flush=True)
            continue
        collect = name in {"full_engineered", "sparse_ortho", "ortho_ratios"}
        run_named(df, name, specs[name], collect_importance=collect)
    return pd.read_csv(results_path())


def prune_features(
    df: pd.DataFrame,
    base_name: str,
    features: list[str],
    min_keep: int = 12,
    drop_frac: float = 0.25,
) -> list[str]:
    """Drop the weakest engineered columns by SHAP; always keep cats + core size."""
    model, cats = fit_full(df, features)
    shap = shap_mean_abs(model, df, features, cats)
    shap.rename("mean_abs_shap").to_csv(
        RESULTS_DIR / f"shap_{base_name}.csv", header=True
    )
    protected = {"top", "type", "family", "price", "est_min", "parts", "steps"}
    ranked = [c for c in shap.index if c not in protected]
    n_drop = max(0, int(len(ranked) * drop_frac))
    drop = set(ranked[-n_drop:]) if n_drop else set()
    pruned = [c for c in features if c not in drop]
    if len(pruned) < min_keep:
        pruned = features
    return pruned


def run_pruned(df: pd.DataFrame, source: str = "full_engineered") -> dict:
    specs = feature_sets()
    feats = specs[source]["features"]
    pruned = prune_features(df, source, feats)
    spec = {
        "features": pruned,
        "notes": f"SHAP-pruned {source}; dropped {len(feats) - len(pruned)} cols",
    }
    return run_named(df, f"{source}_pruned", spec, collect_importance=True)


def run_hp_grid(df: pd.DataFrame, features: list[str], tag: str) -> pd.DataFrame:
    """Highest-yield slice of the planned grid: depth x lr, l2 fixed at 3."""
    rows = []
    for depth in (4, 6, 8):
        for lr in (0.03, 0.08):
            spec = {
                "features": features,
                "params": {
                    "depth": depth,
                    "learning_rate": lr,
                    "l2_leaf_reg": 3,
                    "iterations": 800,
                },
                "notes": f"HP grid on {tag}: depth={depth} lr={lr} l2=3",
            }
            name = f"hp_{tag}_d{depth}_lr{lr}_l2{3}"
            rec = run_named(df, name, spec)
            rows.append(rec["row"])
    return pd.DataFrame(rows)


def _best_row(exclude_prefix: tuple[str, ...] = ("hp_",)) -> pd.Series:
    log = pd.read_csv(results_path())
    mask = ~log["name"].astype(str).str.startswith(exclude_prefix)
    return log.loc[mask].sort_values("mean_mae").iloc[0]


def main() -> None:
    from ikea.features import engineer_features

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading and engineering features...", flush=True)
    df = engineer_features(load_train())
    print(f"Train rows with ease: {len(df)}", flush=True)
    print("=== Feature-set loop ===", flush=True)
    run_feature_set_loop(df)

    print("=== SHAP prune of full_engineered ===", flush=True)
    run_pruned(df, "full_engineered")

    best = _best_row()
    print(f"Best so far: {best['name']} MAE={best['mean_mae']:.5f}", flush=True)
    best_feats = json.loads(best["features"])
    tag = str(best["name"]).replace(" ", "_")[:24]
    print(f"=== Light HP grid on {best['name']} ===", flush=True)
    run_hp_grid(df, best_feats, tag)
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
