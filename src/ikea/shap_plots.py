"""SHAP beeswarm (all features) plus SHAP-by-level plots for categoricals."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from ikea.explain import SHAP_PREFIX
from ikea.features import ALL_CATS
from ikea.paths import RESULTS_DIR, TEST_SHAP_CSV

RNG = np.random.default_rng(42)


def _load() -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_csv(TEST_SHAP_CSV)
    shap_cols = [c for c in df.columns if c.startswith(SHAP_PREFIX)]
    feats = [c[len(SHAP_PREFIX) :] for c in shap_cols]
    return df, feats


def _mean_abs(df: pd.DataFrame, feats: list[str]) -> pd.Series:
    return pd.Series(
        {f: np.abs(df[f"{SHAP_PREFIX}{f}"]).mean() for f in feats}
    ).sort_values(ascending=True)


def beeswarm_png(path, df: pd.DataFrame, feats: list[str]) -> None:
    order = _mean_abs(df, feats)
    n = len(order)
    fig_h = max(14.0, 0.34 * n + 1.8)
    fig, ax = plt.subplots(figsize=(11.5, fig_h))
    cmap = plt.colormaps["coolwarm"]

    for i, feat in enumerate(order.index):
        shap = df[f"{SHAP_PREFIX}{feat}"].to_numpy(dtype=float)
        jitter = RNG.uniform(-0.28, 0.28, size=len(shap))
        y = np.full(len(shap), i, dtype=float) + jitter
        if feat in ALL_CATS:
            ax.scatter(shap, y, s=4, c="#8a8a8a", alpha=0.28, linewidths=0, rasterized=True)
        else:
            raw = pd.to_numeric(df[feat], errors="coerce")
            color = raw.rank(pct=True).fillna(0.5).to_numpy()
            ax.scatter(
                shap, y, s=4, c=color, cmap=cmap, vmin=0, vmax=1,
                alpha=0.35, linewidths=0, rasterized=True,
            )

    ax.axvline(0, color="#333", lw=0.8)
    ax.set_yticks(range(n))
    ax.set_yticklabels(order.index, fontsize=8)
    ax.set_xlabel("SHAP value (impact on predicted ease)")
    ax.set_title(
        "Test-set SHAP beeswarm — all model features\n"
        "Color = feature value percentile (blue=low, red=high). "
        "Categoricals in gray."
    )
    ax.set_ylim(-0.8, n - 0.2)
    sm = ScalarMappable(norm=Normalize(0, 1), cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.02, pad=0.02)
    cbar.set_label("Numeric feature value (percentile)")
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}", flush=True)


def _levels_to_plot(df: pd.DataFrame, feat: str, shap: pd.Series, max_levels: int = 25) -> list[str]:
    counts = df[feat].astype("string").fillna("__missing__").value_counts()
    # Prefer frequent levels so the strip is readable; keep at least n=15.
    keep = counts[counts >= 15]
    if keep.empty:
        keep = counts.head(max_levels)
    keep = keep.head(max_levels)
    means = (
        shap.groupby(df[feat].astype("string").fillna("__missing__"))
        .mean()
        .reindex(keep.index)
        .sort_values()
    )
    return list(means.index)


def categorical_png(path, df: pd.DataFrame) -> None:
    cats = [c for c in ALL_CATS if f"{SHAP_PREFIX}{c}" in df.columns]
    fig, axes = plt.subplots(len(cats), 1, figsize=(11.5, 4.2 * len(cats)))
    if len(cats) == 1:
        axes = [axes]
    for ax, feat in zip(axes, cats):
        shap = df[f"{SHAP_PREFIX}{feat}"]
        levels = _levels_to_plot(df, feat, shap)
        lab = df[feat].astype("string").fillna("__missing__")
        for i, lev in enumerate(levels):
            s = shap[lab == lev].to_numpy(dtype=float)
            jitter = RNG.uniform(-0.22, 0.22, size=len(s))
            ax.scatter(
                s, np.full(len(s), i) + jitter,
                s=5, c="#4a4a4a", alpha=0.25, linewidths=0, rasterized=True,
            )
            ax.plot(np.mean(s), i, "o", color="#003399", ms=5, zorder=3)
        ax.axvline(0, color="#333", lw=0.8)
        ax.set_yticks(range(len(levels)))
        ax.set_yticklabels(
            [f"{lev}  (n={(lab == lev).sum()})" for lev in levels],
            fontsize=8,
        )
        ax.set_title(f"SHAP for {feat} by category (n≥15, up to 25 levels; navy = mean)")
        ax.set_xlabel("SHAP value")

    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}", flush=True)


def _binned_mean(x: np.ndarray, y: np.ndarray, n_bins: int = 18) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = pd.DataFrame({"x": x, "y": y}).dropna()
    d["bin"] = pd.qcut(d["x"], n_bins, duplicates="drop")
    g = d.groupby("bin", observed=True)
    xc = g["x"].mean().to_numpy()
    mu = g["y"].mean().to_numpy()
    se = g["y"].sem().fillna(0).to_numpy()
    return xc, mu, se


def dependence_png(
    path,
    df: pd.DataFrame,
    feat: str = "url_slug_len",
    color_col: str = "top",
) -> None:
    """SHAP dependence (scatter + binned mean). PDP cousin that stays on-manifold."""
    shap = df[f"{SHAP_PREFIX}{feat}"].to_numpy(dtype=float)
    x = pd.to_numeric(df[feat], errors="coerce").to_numpy(dtype=float)
    kitchen = (
        df[color_col].astype("string").eq("Kitchen, appliances & supplies").fillna(False).to_numpy(dtype=bool)
    )

    fig, axes = plt.subplots(
        2, 1, figsize=(11.2, 8.2), sharex=True,
        gridspec_kw={"height_ratios": [3.4, 1.0]},
    )
    ax, axh = axes

    ax.scatter(
        x[~kitchen], shap[~kitchen],
        s=10, c="#4c78a8", alpha=0.28, linewidths=0, rasterized=True, label="Not kitchen",
    )
    ax.scatter(
        x[kitchen], shap[kitchen],
        s=10, c="#f58518", alpha=0.28, linewidths=0, rasterized=True, label="Kitchen",
    )
    ax.axhline(0, color="#333", lw=0.8)

    xc, mu, se = _binned_mean(x, shap)
    ax.fill_between(xc, mu - 1.96 * se, mu + 1.96 * se, color="#222", alpha=0.12, zorder=3)
    ax.plot(xc, mu, color="#111", lw=2.2, zorder=4, label="Binned mean (all)")

    for mask, color, lab in (
        (~kitchen, "#4c78a8", "Mean, not kitchen"),
        (kitchen, "#c44e00", "Mean, kitchen"),
    ):
        xc_g, mu_g, _ = _binned_mean(x[mask], shap[mask], n_bins=12)
        ax.plot(xc_g, mu_g, color=color, lw=1.6, ls="--", zorder=4, label=lab)

    ax.set_ylabel("SHAP value for url_slug_len")
    ax.set_title(
        "SHAP dependence for url_slug_len\n"
        "Each dot is one test product. Solid line ≈ PDP of the SHAP effect; "
        "dashed lines split kitchen vs everything else."
    )
    ax.legend(loc="upper right", fontsize=8, framealpha=0.92)
    ax.set_ylim(np.nanpercentile(shap, 0.5) - 0.01, np.nanpercentile(shap, 99.5) + 0.01)

    ax.axvspan(30, 50, color="#4c78a8", alpha=0.06, zorder=0)
    ax.axvspan(60, 85, color="#f58518", alpha=0.07, zorder=0)
    ax.axvspan(100, 125, color="#54a24b", alpha=0.07, zorder=0)
    ax.text(40, ax.get_ylim()[1] * 0.92, "simple names", ha="center", fontsize=8, color="#333")
    ax.text(72, ax.get_ylim()[1] * 0.92, "kitchen SKU template", ha="center", fontsize=8, color="#333")
    ax.text(110, ax.get_ylim()[1] * 0.92, "finish-word pileup", ha="center", fontsize=8, color="#333")

    axh.hist(x[~kitchen], bins=40, color="#4c78a8", alpha=0.65, label="Not kitchen")
    axh.hist(x[kitchen], bins=40, color="#f58518", alpha=0.65, label="Kitchen")
    axh.set_xlabel("url_slug_len (characters in /p/… slug)")
    axh.set_ylabel("Count")
    axh.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}", flush=True)


def main() -> None:
    df, feats = _load()
    print(f"rows={len(df)} features={len(feats)}", flush=True)
    beeswarm_png(RESULTS_DIR / "shap_beeswarm.png", df, feats)
    categorical_png(RESULTS_DIR / "shap_categorical.png", df)
    dependence_png(RESULTS_DIR / "shap_dependence_url_slug_len.png", df)


if __name__ == "__main__":
    main()
