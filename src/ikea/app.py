"""FastAPI app: lookup SHAP explanations by product id, plus static frontend."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from ikea.explain import SHAP_PREFIX
from ikea.feature_dict import describe
from ikea.paths import STATIC_DIR, TEST_IMAGE_CSV, TEST_SHAP_CSV

TOP_K = 8

app = FastAPI(title="IKEA ease SHAP explorer")
_df: pd.DataFrame | None = None
_id_index: dict[str, int] | None = None
_shap_mtime: float | None = None
_images: dict[str, str] = {}
_images_mtime: float | None = None


def _load() -> pd.DataFrame:
    global _df, _id_index, _shap_mtime
    if not TEST_SHAP_CSV.exists():
        raise HTTPException(
            status_code=503,
            detail="SHAP file missing. Run: python -m ikea.explain",
        )
    mtime = TEST_SHAP_CSV.stat().st_mtime
    if _df is not None and _shap_mtime == mtime:
        return _df
    _df = pd.read_csv(TEST_SHAP_CSV)
    _df["id"] = _df["id"].astype(str)
    _id_index = {i: n for n, i in enumerate(_df["id"].tolist())}
    _shap_mtime = mtime
    return _df


def _load_images() -> dict[str, str]:
    global _images, _images_mtime
    if not TEST_IMAGE_CSV.exists():
        return {}
    mtime = TEST_IMAGE_CSV.stat().st_mtime
    if _images_mtime is not None and mtime == _images_mtime:
        return _images
    img = pd.read_csv(TEST_IMAGE_CSV, dtype={"id": str})
    img = img.drop_duplicates("id", keep="last")
    have = img.loc[img["image_url"].fillna("").ne("")]
    _images = dict(zip(have["id"].astype(str), have["image_url"].astype(str)))
    _images_mtime = mtime
    return _images


def _fmt(val: Any) -> str:
    if val is None or (isinstance(val, float) and (math.isnan(val) or pd.isna(val))):
        return "—"
    if isinstance(val, float):
        if val == int(val) and abs(val) < 1e6:
            return str(int(val))
        return f"{val:.4g}"
    return str(val)


def _explain_row(row: pd.Series) -> dict:
    shap_cols = [c for c in row.index if str(c).startswith(SHAP_PREFIX)]
    items = []
    for c in shap_cols:
        feat = str(c)[len(SHAP_PREFIX) :]
        items.append(
            {
                "name": feat,
                "value": _fmt(row[feat] if feat in row.index else None),
                "shap": float(row[c]),
                "description": describe(feat),
            }
        )
    items.sort(key=lambda x: abs(x["shap"]), reverse=True)
    top = items[:TOP_K]
    rest = items[TOP_K:]
    others_shap = float(sum(x["shap"] for x in rest))
    pred = float(row["prediction"])
    raw = float(row["prediction_raw"])
    pid = str(row["id"])
    return {
        "id": pid,
        "name": None if pd.isna(row.get("name")) else str(row["name"]),
        "type": _fmt(row.get("type")),
        "top_category": _fmt(row.get("top")),
        "image_url": _load_images().get(pid),
        "product_url": None if pd.isna(row.get("url")) else str(row["url"]),
        "prediction": pred,
        "prediction_raw": raw,
        "clipped": abs(pred - raw) > 1e-6,
        "base_value": float(row["base_value"]),
        "top": top,
        "others": {
            "name": "others",
            "n": len(rest),
            "shap": others_shap,
            "description": describe("others"),
        },
    }


@app.get("/api/random")
def api_random() -> dict:
    df = _load()
    ease = pd.to_numeric(df["ease_n"], errors="coerce")
    pool = df.loc[ease.notna() & (ease >= 5)]
    if pool.empty:
        raise HTTPException(status_code=503, detail="No products with ease_n >= 5")
    row = pool.sample(1, random_state=None).iloc[0]
    return _explain_row(row)


@app.get("/api/item")
def api_item(id: str = Query(..., min_length=1)) -> dict:
    df = _load()
    key = id.strip()
    idx = _id_index or {}
    if key not in idx:
        raise HTTPException(status_code=404, detail=f"id not found: {key}")
    return _explain_row(df.iloc[idx[key]])


@app.get("/api/images/status")
def api_image_status() -> dict:
    df = _load()
    n = len(df)
    have = len(_load_images())
    return {"test_rows": n, "with_image": have}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
