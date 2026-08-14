"""Fetch og:image URLs for every test product. Resumable; writes incrementally."""

from __future__ import annotations

import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from ikea.experiments import load_test
from ikea.paths import RESULTS_DIR, TEST_IMAGE_CSV

OG_RE = re.compile(
    r'property="og:image"\s+content="([^"]+)"|content="(https://[^"]+)"\s+property="og:image"',
    re.IGNORECASE,
)
UA = "ikea-ease-explorer/0.1 (research; local datathon)"
WORKERS = 4
TIMEOUT = 20
_WRITE_LOCK = threading.Lock()


def _parse_og_image(html: str) -> str | None:
    m = OG_RE.search(html)
    if not m:
        return None
    return m.group(1) or m.group(2)


def _fetch_one(product_id: str, url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            html = resp.read().decode("utf-8", "replace")
            status = getattr(resp, "status", 200)
        image = _parse_og_image(html)
        return {
            "id": product_id,
            "product_url": url,
            "image_url": image or "",
            "status": "ok" if image else "no_og_image",
            "http_status": int(status),
            "error": "",
        }
    except urllib.error.HTTPError as e:
        return {
            "id": product_id,
            "product_url": url,
            "image_url": "",
            "status": "http_error",
            "http_status": int(e.code),
            "error": str(e.reason)[:200],
        }
    except Exception as e:  # noqa: BLE001 — want every failure recorded
        return {
            "id": product_id,
            "product_url": url,
            "image_url": "",
            "status": "error",
            "http_status": "",
            "error": f"{type(e).__name__}: {e}"[:200],
        }


def _load_done() -> set[str]:
    if not TEST_IMAGE_CSV.exists():
        return set()
    done = pd.read_csv(TEST_IMAGE_CSV, dtype={"id": str})
    ok = done.loc[done["status"].eq("ok") & done["image_url"].fillna("").ne(""), "id"]
    return set(ok.astype(str))


def _append(row: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([row])
    with _WRITE_LOCK:
        header = not TEST_IMAGE_CSV.exists()
        frame.to_csv(TEST_IMAGE_CSV, mode="a", header=header, index=False)


def main() -> None:
    test = load_test()
    test["id"] = test["id"].astype(str)
    done = _load_done()
    todo = test.loc[~test["id"].isin(done), ["id", "url"]]
    print(f"test={len(test)} already_ok={len(done)} remaining={len(todo)}", flush=True)
    if todo.empty:
        print("nothing to fetch", flush=True)
        return

    n_ok = n_fail = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futs = {
            pool.submit(_fetch_one, row.id, row.url): row.id
            for row in todo.itertuples(index=False)
        }
        for i, fut in enumerate(as_completed(futs), start=1):
            rec = fut.result()
            _append(rec)
            if rec["status"] == "ok":
                n_ok += 1
            else:
                n_fail += 1
            if i % 50 == 0 or i == len(futs):
                elapsed = time.time() - t0
                rate = i / elapsed if elapsed else 0
                print(
                    f"{i}/{len(futs)}  ok={n_ok} fail={n_fail}  "
                    f"{rate:.1f}/s  last={rec['id']} {rec['status']}",
                    flush=True,
                )

    all_rows = pd.read_csv(TEST_IMAGE_CSV, dtype={"id": str})
    # keep latest row per id
    all_rows = all_rows.drop_duplicates("id", keep="last")
    all_rows.to_csv(TEST_IMAGE_CSV, index=False)
    n_have = all_rows["image_url"].fillna("").ne("").sum()
    print(f"done. unique ids={len(all_rows)} with_image={n_have}", flush=True)


if __name__ == "__main__":
    main()
