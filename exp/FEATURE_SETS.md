# Feature-set recommendations

5-fold CatBoost MAE, nested 15% early-stopping split from the 4 training folds (never the outer val fold). Default model: depth 6, learning_rate 0.12, 800 iterations, MAE loss. Rows with missing `ease` dropped (n=15,054).

Protocol and builders: `src/ikea/`. Full log: `exp/results/feature_set_cv.csv`.

## Lessons

**What moved MAE**

- **Name structure is the highest-yield engineered group.** `family` (IKEA series) is the #2 SHAP feature after `type`. Ablating name extracts from the full set raises MAE 0.0650 → 0.0709. Dimensions (`dim_h`), `family2`, `has_finish_words`, and slug/`n_name_slashes` also contribute. Most binary hardware flags (`has_wardrobe`, `has_recycling`, `has_pullout`, …) are near-zero SHAP — keep `family` / dims / a couple of flags, not the whole kitchen-sink of keywords.
- **Ratios orthogonalize the two collinear blocks and beat PCA.** `pages_per_manual`, `pages_per_step`, `est_factor` (`est_min/score`), `kinds_per_part`, `price_per_part` all outrank raw `score`/`parts` in SHAP. Ablating ratios: 0.0650 → 0.0681. In-fold PCA of the raw blocks is **worse than the raw baseline** (0.0879 vs 0.0843).
- **`log_ease_n` is real signal, not just a leak of missingness.** It is #3 SHAP. Adding `ease_est` + `log_ease_n` to the raw baseline: 0.0843 → 0.0759. Ablating meta from the full set: 0.0650 → 0.0688.
- **Manual-id extracts are modest but real.** `mean_manual_revision` / `max_manual_revision` and `url_slug_len` help; ablating the whole id/url/manual group: 0.0650 → 0.0671.

**What failed or is redundant**

- `sub` ≡ `type` (only 16 rows have both null). `analyzed` ≡ `manuals`. `score` ≡ `steps * parts`. Drop all three.
- `has_manual_url` ≡ `manuals == 1`. Do not use.
- `id_is_combo` (leading `s`) ≡ `ease_est == true`. Same combo bit; SHAP splits the credit and both rank near the bottom once `family`/`type`/`log_ease_n` are present. Prefer `id_is_combo` if you refuse meta columns.
- All URLs are `us/en` — locale is useless. Slug length still helps a little.
- Clipping predictions to [1, 5] does nothing (target already sits in ~1.7–5).
- SHAP-pruning 15 weak columns does not help (0.0653 vs 0.0650).
- Depth 4 or lr 0.03 underfits at 800 trees. Depth 8 + lr 0.08 is the only HP cell that beat the default.

**HP (on `full_engineered` only)**

| depth | lr   | MAE   |
| ----- | ---- | ----- |
| 4     | 0.03 | 0.0933 |
| 4     | 0.08 | 0.0789 |
| 6     | 0.03 | 0.0785 |
| 6     | 0.08 | 0.0671 |
| 6     | 0.12 | **0.0650** (default feature-set run) |
| 8     | 0.03 | 0.0691 |
| 8     | 0.08 | **0.0613** |

## All feature-set scores

| set | n | mean MAE | std | vs baseline |
| --- | - | -------- | --- | ----------- |
| pca_blocks | — | 0.0879 | 0.0035 | +0.0036 |
| baseline_raw | 10 | 0.0843 | 0.0031 | 0 |
| baseline_raw_noclip | 10 | 0.0844 | 0.0031 | +0.0000 |
| ortho_ratios | 29 | 0.0805 | 0.0024 | −0.0039 |
| id_manual_struct | 17 | 0.0800 | 0.0029 | −0.0044 |
| baseline_plus_meta | 12 | 0.0759 | 0.0033 | −0.0085 |
| name_struct | 39 | 0.0756 | 0.0032 | −0.0088 |
| sparse_ortho | 54 | 0.0721 | 0.0032 | −0.0123 |
| ablation_no_name | 39 | 0.0709 | 0.0019 | −0.0134 |
| ablation_no_meta | 67 | 0.0688 | 0.0026 | −0.0155 |
| ablation_no_ratios | 49 | 0.0681 | 0.0029 | −0.0162 |
| ablation_no_id_manual | 61 | 0.0671 | 0.0021 | −0.0173 |
| full_engineered_pruned | 54 | 0.0653 | 0.0025 | −0.0190 |
| full_engineered | 69 | 0.0650 | 0.0023 | −0.0194 |
| full_engineered + depth8/lr0.08 | 69 | **0.0613** | 0.0026 | −0.0230 |

## Three options

### 1. Simplest competitive — `baseline_plus_meta`

MAE **0.0759 ± 0.0033** (12 columns). Two extra fields (`ease_est`, `log_ease_n`) capture most of the “popular / combo” effect without any text parsing.

```
price, manuals, pages, steps, kinds, parts, score, est_min, top, type,
ease_est, log_ease_n
```

If you want a still-simple set that is *engineered* rather than meta: use `name_struct` (MAE 0.0756) — `family` + dims + a few flags on top of the raw baseline, no `ease_n`.

### 2. Best CV — `full_engineered` with depth=8, lr=0.08

MAE **0.0613 ± 0.0026**. Same 69 columns as `full_engineered` (score dropped; ratios + name + id/manual + meta). Default depth 6 / lr 0.12 is 0.0650 if you want a slightly more conservative tree.

```
price, manuals, pages, steps, kinds, parts, est_min, top, type,
parts_per_step, kinds_per_part, parts_per_kind, steps_per_kind,
est_min_per_part, est_min_per_step, est_min_per_page,
pages_per_manual, pages_per_step, steps_per_page, est_factor,
parts_minus_kinds, log_price, log_steps, log_parts, log_pages,
log_est_min, log_kinds, log_manuals, price_per_part,
family, family2, n_families, name_token_count, n_name_slashes,
has_finish_words, dim_w, dim_d, dim_h, max_dim, n_dims,
has_drawer, has_door, has_shelf, has_glass, has_recycling,
has_wardrobe, has_bed, has_table, has_chair, has_sofa,
has_cabinet, has_sink, has_oven, has_pullout, has_front,
n_drawers, n_doors, n_shelves, n_fronts,
id_is_combo, n_manual_listed, n_unique_manuals, manual_dup_count,
max_manual_revision, mean_manual_revision, url_slug_len, url_hyphen_count,
ease_est, log_ease_n
```

Categoricals for CatBoost: `top`, `type`, `family`, `family2`, `ease_est`.

### 3. Best without `ease_n` / `ease_est` — `ablation_no_meta`

MAE **0.0688 ± 0.0026**. Combo status still present via `id_is_combo`. Use this if rating volume feels like a popularity feature rather than assembly difficulty.

Same list as option 2 minus `ease_est` and `log_ease_n`. Leaner cousin: `sparse_ortho` (54 cols, MAE 0.0721) drops the raw collinear size vars and meta, keeps one size proxy + ratios + name + `id_is_combo`.

## Permutation-importance subsets (depth 8, lr 0.08)

Holdout PI (15% never used for fit or early stopping; 10 shuffles; MAE increase). Full 69-column winner first, then a medium cut, then a small cut from the **medium** PI (not the full PI).

**Full model PI cliffs:** ranks 1–3 (`type`, `log_ease_n`, `family`) at ~0.030–0.034; `pages_per_manual` at 0.019; then a plateau of 0.007–0.010 through rank 12 (`price_per_part`); long tail after that.

| model | n | features | 5-fold MAE |
| --- | - | --- | --- |
| full_engineered d8 | 69 | all engineered | 0.0613 ± 0.0026 |
| perm_medium_top12 | 12 | type, log_ease_n, family, pages_per_manual, top, pages_per_step, url_slug_len, steps_per_kind, mean_manual_revision, est_min_per_page, est_factor, price_per_part | **0.0658 ± 0.0019** |
| perm_small_top5 | 5 | type, log_ease_n, pages_per_manual, pages_per_step, family | **0.0747 ± 0.0008** |

Medium cutoff: keep through the 0.007+ plateau (rank 12). Small cutoff on the medium PI: keep the 0.032+ cluster (ranks 1–5), before the drop to `est_min_per_page` (0.028). CSVs: `exp/results/perm_full_engineered_d8.csv`, `perm_medium_top12.csv`, `perm_small_top5.csv`.

