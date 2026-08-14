# IKEA ease of assembly

Datathon model for [ikea.greg.technology](https://ikea.greg.technology/) **ease-of-assembly** (1–5, higher = easier). Metric is **MAE**.

CatBoost on engineered product structure (IKEA series, ratios, URL slug, review count). Winner CV was **0.0613 ± 0.0026** vs a raw-column baseline of **0.0843**. The checked-in model is that winner with log transforms dropped for interpretability (62 features instead of 69). Trees already had the raw scales, so this is a presentation change, not a new representation.

Submission: [`submission/robert_robison.csv`](submission/robert_robison.csv) (`id`, `ease`).

## Data

| Split | Path | Rows |
| --- | --- | --- |
| Train (labeled) | `data/Train and Test data/ikea_train.csv` | 15,054 after dropping missing `ease` |
| Test | `data/Train and Test data/ikea_test.csv` | 4,258 |

Field guesses: `data/data dictionary.txt`. Model feature meanings: [`docs/feature_dictionary.md`](docs/feature_dictionary.md). Task brief: [`docs/task.md`](docs/task.md).

Never passed to the model as raw text: `id`, `name`, `url`, `manual_ids`, `manual_url`. Dropped as duplicates: `sub` (= `type`), `analyzed` (= `manuals`), `score` (= `steps * parts`).

## Model

`full_engineered` CatBoost, MAE loss, depth 8, learning rate 0.08, 800 iterations. Five-fold shuffled CV with a nested 15% early-stopping split from the training folds only.

What actually moved MAE (see [`exp/FEATURE_SETS.md`](exp/FEATURE_SETS.md)):

- **Name structure** — IKEA series (`family` / `family2`) is the biggest engineered group.
- **Ratios** — `pages_per_manual`, `pages_per_step`, `est_factor`, `price_per_part` beat PCA of the collinear size/docs blocks.
- **`ease_n`** — number of site ratings; real signal, not just missingness.
- **`url_slug_len`** — character length of the `/p/…` slug. About 70% of its variance is between `type`s (kitchen URLs are longer); the rest is a within-aisle “how stuffed is this SKU’s recipe” proxy that `top`/`type` cannot encode.

## Setup

Python 3.13+. Uses [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Reproduce

```bash
# Fit on all labeled train rows, write test SHAP CSV + submission
uv run python -m ikea.explain

# Submission only
uv run python -m ikea.submit

# SHAP beeswarm, categorical strips, url_slug_len dependence
uv run python -m ikea.shap_plots

# Scrape og:image URLs for the explorer (resumable)
uv run python -m ikea.fetch_images
```

SHAP table and fitted model land in `exp/results/` (`ikea_test_with_shap.csv`, `full_engineered_d8.cbm`).

## Explorer

Local SHAP waterfall for a test product (lookup by id, or random id with `ease_n >= 5`).

```bash
uv run uvicorn ikea.app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. The app reloads the SHAP CSV and image URL table when those files change.

## Layout

```
src/ikea/          features, CV, experiments, explain, FastAPI app
static/            explorer UI
data/              train / test CSVs
docs/              task + feature dictionary
exp/               notebooks, CV log, SHAP plots
submission/        {name}.csv predictions
```
