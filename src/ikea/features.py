"""SME-driven feature engineering for IKEA ease-of-assembly.

Raw high-cardinality columns (id, name, url, manual_ids, manual_url) are
parsed into structured fields and must not be passed to the model as-is.
"""

from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import pandas as pd

FAMILY_TOKEN_RE = re.compile(
    r"^[A-ZÄÖÅÜÉÆØ][A-ZÄÖÅÜÉÆØa-zäöåüéæø\-]{2,}$"
)
NUM_RE = r"(?:\d+\s+\d+/\d+|\d+/\d+|\d+(?:\.\d+)?)"
DIM_SEQ_RE = re.compile(rf"(?:{NUM_RE})(?:x(?:{NUM_RE})){{1,2}}", re.IGNORECASE)
AA_RE = re.compile(r"AA-(\d+)-(\d+)-(\d+)")
SLUG_RE = re.compile(r"/p/([^/]+)/?")
LOCALE_RE = re.compile(r"ikea\.com/([^/]+)/([^/]+)/")

FINISH_RE = re.compile(
    r"\b(matte|veneer|stained|gloss|lacquer|foil|oak|walnut)\b",
    re.IGNORECASE,
)

HARDWARE_FLAGS: dict[str, re.Pattern[str]] = {
    "has_drawer": re.compile(r"drawer|drwr", re.IGNORECASE),
    "has_door": re.compile(r"\bdoors?\b|\bdrs?\b", re.IGNORECASE),
    "has_shelf": re.compile(r"shelf|shelves", re.IGNORECASE),
    "has_glass": re.compile(r"\bglass\b", re.IGNORECASE),
    "has_recycling": re.compile(r"recycl", re.IGNORECASE),
    "has_wardrobe": re.compile(r"wardrobe", re.IGNORECASE),
    "has_bed": re.compile(r"\bbeds?\b|\bmattress\b", re.IGNORECASE),
    "has_table": re.compile(r"\btable\b|\bdesk\b|\bbench\b", re.IGNORECASE),
    "has_chair": re.compile(r"\bchairs?\b|\bstools?\b", re.IGNORECASE),
    "has_sofa": re.compile(r"\bsofa\b|\bloveseat\b|\bsectional\b", re.IGNORECASE),
    "has_cabinet": re.compile(r"cabinet|\bcab\b|\bcb\b", re.IGNORECASE),
    "has_sink": re.compile(r"\bsink\b|\bfaucet\b|\bvanity\b", re.IGNORECASE),
    "has_oven": re.compile(r"\boven\b|\bmicro\b", re.IGNORECASE),
    "has_pullout": re.compile(r"pull-?out", re.IGNORECASE),
    "has_front": re.compile(r"\bfronts?\b", re.IGNORECASE),
}

COUNT_PATTERNS: dict[str, re.Pattern[str]] = {
    "n_drawers": re.compile(r"(\d+)\s*(?:drawers?|drwrs?)", re.IGNORECASE),
    "n_doors": re.compile(r"(\d+)\s*(?:doors?|drs)\b", re.IGNORECASE),
    "n_shelves": re.compile(r"(\d+)\s*(?:shelves|shelf)", re.IGNORECASE),
    "n_fronts": re.compile(r"(\d+)\s*fronts?", re.IGNORECASE),
}

# Columns never used as model inputs (raw identifiers / free text).
DROP_ALWAYS = ("id", "name", "url", "manual_ids", "manual_url", "sub", "analyzed")

FEATURE_GROUPS: dict[str, list[str]] = {
    "baseline_num": [
        "price",
        "manuals",
        "pages",
        "steps",
        "kinds",
        "parts",
        "score",
        "est_min",
    ],
    "baseline_cat": ["top", "type"],
    "ratios": [
        "parts_per_step",
        "kinds_per_part",
        "parts_per_kind",
        "steps_per_kind",
        "est_min_per_part",
        "est_min_per_step",
        "est_min_per_page",
        "pages_per_manual",
        "pages_per_step",
        "steps_per_page",
        "est_factor",
        "parts_minus_kinds",
        "price_per_part",
    ],
    "name_struct": [
        "family",
        "family2",
        "n_families",
        "name_token_count",
        "n_name_slashes",
        "has_finish_words",
        "dim_w",
        "dim_d",
        "dim_h",
        "max_dim",
        "n_dims",
        "has_drawer",
        "has_door",
        "has_shelf",
        "has_glass",
        "has_recycling",
        "has_wardrobe",
        "has_bed",
        "has_table",
        "has_chair",
        "has_sofa",
        "has_cabinet",
        "has_sink",
        "has_oven",
        "has_pullout",
        "has_front",
        "n_drawers",
        "n_doors",
        "n_shelves",
        "n_fronts",
    ],
    "id_manual": [
        "id_is_combo",
        "n_manual_listed",
        "n_unique_manuals",
        "manual_dup_count",
        "max_manual_revision",
        "mean_manual_revision",
        "url_slug_len",
        "url_hyphen_count",
    ],
    "meta": ["ease_est", "ease_n"],
}

NAME_CATS = ["family", "family2"]
ALL_CATS = ["top", "type", "family", "family2", "ease_est"]


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    den_f = den.astype(float)
    return num.astype(float) / den_f.where(den_f != 0, np.nan)


def _parse_mixed_number(token: str) -> float:
    token = token.strip()
    mixed = re.fullmatch(r"(\d+)\s+(\d+)/(\d+)", token)
    if mixed:
        return int(mixed.group(1)) + int(mixed.group(2)) / int(mixed.group(3))
    frac = re.fullmatch(r"(\d+)/(\d+)", token)
    if frac:
        return int(frac.group(1)) / int(frac.group(2))
    return float(token)


def _extract_dims(name: str) -> tuple[float, float, float, int, float]:
    matches = list(DIM_SEQ_RE.finditer(name))
    if not matches:
        return (np.nan, np.nan, np.nan, 0, np.nan)
    parts = re.split(r"x", matches[-1].group(0), flags=re.IGNORECASE)
    nums = [_parse_mixed_number(p) for p in parts]
    w = nums[0] if len(nums) > 0 else np.nan
    d = nums[1] if len(nums) > 1 else np.nan
    h = nums[2] if len(nums) > 2 else np.nan
    present = [x for x in (w, d, h) if pd.notna(x)]
    max_dim = max(present) if present else np.nan
    return (w, d, h, len(present), max_dim)


def _is_family_token(token: str) -> bool:
    token = token.strip("/,.-")
    if len(token) < 3:
        return False
    letters = [c for c in token if c.isalpha()]
    if not letters:
        return False
    n_upper = sum(1 for c in letters if c.isupper() or c in "ÄÖÅÜÉÆØ")
    return n_upper / len(letters) >= 0.8 and FAMILY_TOKEN_RE.match(token) is not None


def _parse_families(name: str) -> tuple[str, str, int]:
    head = name.split(" - ")[0]
    tokens = re.split(r"[\s/]+", head)
    families: list[str] = []
    for tok in tokens:
        if not tok:
            continue
        if _is_family_token(tok):
            families.append(tok.upper())
        elif families:
            break
    family = families[0] if families else "__none__"
    family2 = families[1] if len(families) > 1 else "__none__"
    return family, family2, max(len(families), 1)


def _count_first(pattern: re.Pattern[str], name: str) -> int:
    m = pattern.search(name)
    return int(m.group(1)) if m else 0


def _parse_manual_ids(val: object) -> list[tuple[str, int, int]]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return []
    found = AA_RE.findall(str(val))
    return [(num, int(rev), int(suf)) for num, rev, suf in found]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered columns. Does not drop raw text/id columns."""
    out = df.copy()
    names = out["name"].fillna("").astype(str)
    urls = out["url"].fillna("").astype(str)
    ids = out["id"].astype(str)

    steps = out["steps"].astype(float)
    parts = out["parts"].astype(float)
    kinds = out["kinds"].astype(float)
    pages = out["pages"].astype(float)
    manuals = out["manuals"].astype(float)
    score = out["score"].astype(float)
    est_min = out["est_min"].astype(float)
    price = out["price"].astype(float)

    out["parts_per_step"] = _safe_div(parts, steps)
    out["kinds_per_part"] = _safe_div(kinds, parts)
    out["parts_per_kind"] = _safe_div(parts, kinds)
    out["steps_per_kind"] = _safe_div(steps, kinds)
    out["est_min_per_part"] = _safe_div(est_min, parts)
    out["est_min_per_step"] = _safe_div(est_min, steps)
    out["est_min_per_page"] = _safe_div(est_min, pages)
    out["pages_per_manual"] = _safe_div(pages, manuals)
    out["pages_per_step"] = _safe_div(pages, steps)
    out["steps_per_page"] = _safe_div(steps, pages)
    out["est_factor"] = _safe_div(est_min, score)
    out["parts_minus_kinds"] = parts - kinds
    out["price_per_part"] = _safe_div(price, parts)

    fam = names.map(_parse_families)
    out["family"] = fam.map(lambda x: x[0])
    out["family2"] = fam.map(lambda x: x[1])
    out["n_families"] = fam.map(lambda x: x[2]).astype(int)
    out["name_token_count"] = names.str.split().str.len().fillna(0).astype(int)
    out["n_name_slashes"] = names.str.count("/")
    out["has_finish_words"] = names.map(lambda s: int(bool(FINISH_RE.search(s))))

    dims = names.map(_extract_dims)
    out["dim_w"] = dims.map(lambda x: x[0])
    out["dim_d"] = dims.map(lambda x: x[1])
    out["dim_h"] = dims.map(lambda x: x[2])
    out["n_dims"] = dims.map(lambda x: x[3]).astype(int)
    out["max_dim"] = dims.map(lambda x: x[4])

    for col, pat in HARDWARE_FLAGS.items():
        out[col] = names.map(lambda s, p=pat: int(bool(p.search(s))))
    for col, pat in COUNT_PATTERNS.items():
        out[col] = names.map(lambda s, p=pat: _count_first(p, s))

    parsed = out["manual_ids"].map(_parse_manual_ids)
    out["n_manual_listed"] = parsed.map(len).astype(int)
    out["n_unique_manuals"] = parsed.map(lambda xs: len({x[0] for x in xs})).astype(int)
    out["manual_dup_count"] = out["n_manual_listed"] - out["n_unique_manuals"]
    out["max_manual_revision"] = parsed.map(
        lambda xs: max((x[1] for x in xs), default=0)
    ).astype(int)
    out["mean_manual_revision"] = parsed.map(
        lambda xs: float(np.mean([x[1] for x in xs])) if xs else 0.0
    )
    out["has_manual_url"] = out["manual_url"].notna().astype(int)

    slugs = urls.map(lambda u: m.group(1) if (m := SLUG_RE.search(u)) else "")
    out["url_slug_len"] = slugs.str.len().astype(int)
    out["url_hyphen_count"] = slugs.str.count("-").astype(int)
    out["id_is_combo"] = ids.str.lower().str.startswith("s").astype(int)

    ease_est = out["ease_est"]
    out["ease_est"] = np.where(
        ease_est.isna(),
        "missing",
        ease_est.astype(str).str.lower(),
    )
    if "ease_n" in out.columns:
        out["ease_n"] = pd.to_numeric(out["ease_n"], errors="coerce")

    for col in ("top", "type", "family", "family2"):
        out[col] = out[col].astype("string").fillna("__missing__")

    return out


def cat_columns_in(cols: Iterable[str]) -> list[str]:
    return [c for c in ALL_CATS if c in set(cols)]
