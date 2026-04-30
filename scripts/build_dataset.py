#!/usr/bin/env python3
"""
Etsy Image Pairs Dataset Builder

Fetches active Etsy listings (no variations, not personalizable) with at least two
photos, downloads the first two images per listing, and saves a Hugging Face dataset.

Environment variables (required):
  ETSY_KEYSTRING   - Etsy app API key keystring
  ETSY_SHARED_SECRET - Etsy app shared secret

Optional:
  ETSY_TARGET_PAIRS - total pairs to have on disk (default: 10000)
  ETSY_OUTPUT_DIR   - output directory (default: ./data/datasets/etsy_image_pairs)
  ETSY_RESUME       - if 1 (default), load existing dataset and skip listing_ids already saved
  ETSY_CHECKPOINT_EVERY - save dataset every N new pairs (default: 500); lower = safer, higher = faster
  ETSY_EXPORT_METADATA - if 1 (default), write metadata.csv and metadata.json (no image bytes) when a run ends
  ETSY_IMAGE_VARIANT - image URL preference: 570 (default), full, 170, or 75 (Etsy CDN sizes; 570 is fast for embeddings)
  ETSY_DOWNLOAD_WORKERS - parallel CDN downloads per API page batch (default: 20); lower if you see 429s
  ETSY_MAX_IMAGE_SIDE - if set (e.g. 384), resize images with thumbnail after download (smaller Arrow files)
  ETSY_EXCLUDE_DATASET_DIR - if set, load HF dataset(s) and treat all listing_ids as already seen (comma- or semicolon-separated paths for multiple disjoint sources)
  ETSY_BALANCED_KEYWORDS - if 1, round-robin keyword seeds (each seed gets a page before any repeats); default 0 = random shuffle
  ETSY_KEYWORD_SUBSET - optional comma/semicolon-separated subset of KEYWORD_SEEDS to sample from
"""

from __future__ import annotations

import io
import json
import os
import random
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any, Optional

import requests
from datasets import (
    Dataset,
    Features,
    Image as HFImage,
    Value,
    concatenate_datasets,
    load_from_disk,
)
from PIL import Image
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

BASE_URL = "https://api.etsy.com/v3/application"
DEFAULT_TARGET_PAIRS = 10000
DEFAULT_OUTPUT_DIR = "data/datasets/etsy_image_pairs"
REQUEST_SLEEP_SEC = 0.15
# Per-run cap scales with target so 10k pairs is reachable (was fixed at 8k rounds).
MAX_ROUNDS_FACTOR = 50  # max_rounds = max(20_000, target * MAX_ROUNDS_FACTOR)
MAX_ROUNDS_ABSOLUTE_CAP = 600_000
IMAGE_DOWNLOAD_TIMEOUT = 45
DEFAULT_CHECKPOINT_EVERY = 500
DEFAULT_DOWNLOAD_WORKERS = 20

# Etsy listing image JSON keys (variant name -> key)
VARIANT_KEY: dict[str, str] = {
    "full": "url_fullxfull",
    "570": "url_570xN",
    "170": "url_170x135",
    "75": "url_75x75",
}
ALL_VARIANT_KEYS_ORDER = ("url_570xN", "url_fullxfull", "url_170x135", "url_75x75")

KEYWORD_SEEDS = [
    "ceramic mug",
    "linen throw",
    "vintage brooch",
    "wall art print",
    "soy candle",
    "macrame wall hanging",
    "sterling silver ring",
    "handmade pottery",
    "wooden spoon",
    "embroidered pillow",
    "leather wallet",
    "glass pendant",
    "watercolor art",
    "knit scarf",
    "beaded necklace",
    "abstract painting",
    "minimalist poster",
    "clay earrings",
    "woven basket",
    "botanical print",
    "cotton tote bag",
    "brass candlestick",
    "silk scarf",
    "vintage map",
    "terracotta planter",
    "linocut print",
    "resin coaster",
    "felt ornament",
    "stained glass",
    "block print fabric",
    "rattan mirror",
    "concrete planter",
    "hand carved bowl",
    "pressed flower",
    "vintage postcard lot",
    "artisan soap",
]


def _headers() -> dict[str, str]:
    key = os.environ.get("ETSY_KEYSTRING", "").strip()
    secret = os.environ.get("ETSY_SHARED_SECRET", "").strip()
    if not key or not secret:
        print(
            "Set ETSY_KEYSTRING and ETSY_SHARED_SECRET environment variables.",
            file=sys.stderr,
        )
        sys.exit(1)
    return {
        "x-api-key": f"{key}:{secret}",
        "Accept": "application/json",
    }


def _sleep() -> None:
    time.sleep(REQUEST_SLEEP_SEC)


def fetch_active_listings(
    session: requests.Session,
    keywords: str,
    offset: int,
    limit: int = 100,
    includes_images: bool = True,
) -> dict[str, Any]:
    """GET /v3/application/listings/active"""
    params: dict[str, Any] = {
        "keywords": keywords,
        "offset": offset,
        "limit": min(limit, 100),
    }
    if includes_images:
        params["includes"] = "Images"
    url = f"{BASE_URL}/listings/active"
    _sleep()
    r = session.get(url, params=params, timeout=60)
    r.raise_for_status()
    return r.json()


def fetch_listings_batch_with_images(
    session: requests.Session,
    listing_ids: list[int],
) -> Optional[dict[str, Any]]:
    """GET /v3/application/listings/batch with Images included."""
    if not listing_ids:
        return {"results": [], "count": 0}
    ids_str = ",".join(str(i) for i in listing_ids[:100])
    params = {"listing_ids": ids_str, "includes": "Images"}
    url = f"{BASE_URL}/listings/batch"
    _sleep()
    r = session.get(url, params=params, timeout=60)
    if r.status_code != 200:
        return None
    return r.json()


def passes_filters(listing: dict[str, Any]) -> bool:
    if listing.get("has_variations"):
        return False
    if listing.get("is_personalizable"):
        return False
    state = (listing.get("state") or "").lower()
    if state and state != "active":
        return False
    return True


def sorted_images(listing: dict[str, Any]) -> list[dict[str, Any]]:
    imgs = listing.get("images") or []
    if not imgs:
        return []
    return sorted(
        imgs,
        key=lambda im: (
            im.get("rank") if im.get("rank") is not None else 0,
            im.get("listing_image_id") or 0,
        ),
    )


def parse_image_variant() -> str:
    v = os.environ.get("ETSY_IMAGE_VARIANT", "570").strip().lower()
    if v in VARIANT_KEY:
        return v
    return "570"


def parse_max_image_side() -> Optional[int]:
    v = os.environ.get("ETSY_MAX_IMAGE_SIDE", "").strip()
    if not v:
        return None
    try:
        n = int(v)
        return n if n > 0 else None
    except ValueError:
        return None


def parse_download_workers() -> int:
    try:
        w = int(os.environ.get("ETSY_DOWNLOAD_WORKERS", str(DEFAULT_DOWNLOAD_WORKERS)))
    except ValueError:
        w = DEFAULT_DOWNLOAD_WORKERS
    return max(2, min(128, w))


def parse_keyword_subset() -> list[str]:
    raw = os.environ.get("ETSY_KEYWORD_SUBSET", "").strip()
    if not raw:
        return list(KEYWORD_SEEDS)
    parts = [p.strip() for p in raw.replace(";", ",").split(",") if p.strip()]
    valid = [p for p in parts if p in KEYWORD_SEEDS]
    if not valid:
        print(
            "ETSY_KEYWORD_SUBSET had no valid seeds; using full KEYWORD_SEEDS.",
            file=sys.stderr,
        )
        return list(KEYWORD_SEEDS)
    return valid


def image_url_for_img(img: dict[str, Any], preferred_variant: str) -> Optional[str]:
    """Prefer ETSY_IMAGE_VARIANT URL, then fall back to other sizes."""
    primary_key = VARIANT_KEY.get(preferred_variant, VARIANT_KEY["570"])
    order = [primary_key] + [k for k in ALL_VARIANT_KEYS_ORDER if k != primary_key]
    for key in order:
        u = img.get(key)
        if u:
            return str(u)
    return None


def _maybe_resize(im: Image.Image, max_side: Optional[int]) -> Image.Image:
    if not max_side or max_side <= 0:
        return im
    out = im.copy()
    out.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return out


def fetch_pil_from_cdn(url: str, max_side: Optional[int]) -> Image.Image:
    """Download from Etsy CDN only — no API throttle; do not use shared Session."""
    r = requests.get(url, timeout=IMAGE_DOWNLOAD_TIMEOUT, stream=True)
    r.raise_for_status()
    im = Image.open(io.BytesIO(r.content)).convert("RGB")
    return _maybe_resize(im, max_side)


def download_candidate_batch(
    candidates: list[tuple[dict[str, Any], str, str, int, str]],
    max_side: Optional[int],
    max_workers: int,
) -> list[dict[str, Any]]:
    """Parallel CDN fetches for many (listing, url1, url2, listing_id, keyword_seed) rows."""
    if not candidates:
        return []

    pair_images: list[list[Optional[Image.Image]]] = [[None, None] for _ in candidates]
    pair_err: list[Optional[BaseException]] = [None] * len(candidates)

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        future_to_slot: dict[Any, tuple[int, int]] = {}
        for i, (_lst, u1, u2, _lid, _kw) in enumerate(candidates):
            future_to_slot[ex.submit(fetch_pil_from_cdn, u1, max_side)] = (i, 0)
            future_to_slot[ex.submit(fetch_pil_from_cdn, u2, max_side)] = (i, 1)

        for fut in as_completed(future_to_slot):
            pair_i, slot = future_to_slot[fut]
            try:
                pair_images[pair_i][slot] = fut.result()
            except BaseException as err:
                pair_err[pair_i] = err

    rows_out: list[dict[str, Any]] = []
    for i, (listing, _u1, _u2, lid_int, keywords) in enumerate(candidates):
        if pair_err[i] is not None:
            tqdm.write(f"Image download failed listing {lid_int}: {pair_err[i]}")
            continue
        a, b = pair_images[i]
        if a is None or b is None:
            continue
        rows_out.append(
            {
                "image_1": a,
                "image_2": b,
                "listing_id": lid_int,
                "title": listing.get("title") or "",
                "listing_url": listing_url(listing),
                "shop_id": int(listing["shop_id"])
                if listing.get("shop_id") is not None
                else -1,
                "price": format_price(listing),
                "keyword_seed": keywords,
            }
        )
    return rows_out


def format_price(listing: dict[str, Any]) -> str:
    price = listing.get("price")
    if price is None:
        return ""
    if isinstance(price, dict):
        amt = price.get("amount")
        div = price.get("divisor") or 100
        cur = price.get("currency_code") or "USD"
        if amt is None:
            return ""
        try:
            return f"{float(amt) / float(div):.2f} {cur}"
        except (TypeError, ValueError):
            return str(price)
    return str(price)


def listing_url(listing: dict[str, Any]) -> str:
    lid = listing.get("listing_id")
    if lid is None:
        return ""
    return f"https://www.etsy.com/listing/{lid}/"


def enrich_listings_with_images(
    session: requests.Session,
    listings: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Ensure each listing has `images` populated via batch API if missing."""
    need_ids: list[int] = []
    for L in listings:
        lid = L.get("listing_id")
        if lid is None:
            continue
        if not L.get("images"):
            need_ids.append(int(lid))
    if not need_ids:
        return listings

    by_id: dict[int, dict[str, Any]] = {}
    for i in range(0, len(need_ids), 100):
        chunk = need_ids[i : i + 100]
        data = fetch_listings_batch_with_images(session, chunk)
        if not data:
            continue
        for item in data.get("results") or []:
            lid = item.get("listing_id")
            if lid is not None:
                by_id[int(lid)] = item

    out: list[dict[str, Any]] = []
    for L in listings:
        lid = L.get("listing_id")
        if lid is not None and int(lid) in by_id:
            merged = dict(L)
            merged["images"] = by_id[int(lid)].get("images") or []
            # Prefer enriched flags from full listing
            for k in ("has_variations", "is_personalizable", "state"):
                if k in by_id[int(lid)]:
                    merged[k] = by_id[int(lid)][k]
            out.append(merged)
        else:
            out.append(L)
    return out


def build_keyword_offset_queue(rng: random.Random) -> list[tuple[str, int]]:
    """Random keyword + offset pairs; plan-style offsets in [0, 900] plus deeper pages."""
    pairs: list[tuple[str, int]] = []
    keywords = parse_keyword_subset()
    for kw in keywords:
        pairs.append((kw, rng.randint(0, 900)))
        pairs.append((kw, rng.randint(0, 4900)))
        pairs.append((kw, rng.randint(900, 8900)))
    rng.shuffle(pairs)
    return pairs


def build_balanced_keyword_offset_queue(rng: random.Random) -> list[tuple[str, int]]:
    """Round-robin over KEYWORD_SEEDS: each seed gets one (keyword, offset) before any seed repeats."""
    pairs: list[tuple[str, int]] = []
    keywords = parse_keyword_subset()
    for _ in range(3):
        for kw in keywords:
            pairs.append((kw, rng.randint(0, 900)))
    for _ in range(3):
        for kw in keywords:
            pairs.append((kw, rng.randint(0, 4900)))
    for _ in range(3):
        for kw in keywords:
            pairs.append((kw, rng.randint(900, 8900)))
    return pairs


def parse_exclude_dataset_dirs(raw: str) -> list[str]:
    """Split ETSY_EXCLUDE_DATASET_DIR into multiple HF dataset root paths."""
    raw = raw.strip()
    if not raw:
        return []
    # Prefer semicolon (rare in paths); else comma.
    if ";" in raw:
        parts = raw.split(";")
    else:
        parts = raw.split(",")
    return [p.strip() for p in parts if p.strip()]


def load_exclude_listing_ids_many(spec: str) -> set[int]:
    """Union of listing_ids from every valid path in spec (comma/semicolon-separated)."""
    dirs = parse_exclude_dataset_dirs(spec)
    if not dirs:
        return set()
    total: set[int] = set()
    for d in dirs:
        total |= load_exclude_listing_ids(d)
    return total


def load_exclude_listing_ids(exclude_dir: str) -> set[int]:
    """Load listing_id set from an on-disk HF dataset; empty set if missing or invalid."""
    exclude_dir = exclude_dir.strip()
    if not exclude_dir:
        return set()
    if not os.path.isdir(exclude_dir):
        print(
            f"ETSY_EXCLUDE_DATASET_DIR {exclude_dir!r} is not a directory; skipping exclude.",
            file=sys.stderr,
        )
        return set()
    info_path = os.path.join(exclude_dir, "dataset_info.json")
    if not os.path.isfile(info_path):
        print(
            f"ETSY_EXCLUDE_DATASET_DIR {exclude_dir!r} has no dataset_info.json; skipping exclude.",
            file=sys.stderr,
        )
        return set()
    try:
        ds = load_from_disk(exclude_dir)
    except Exception as exc:
        print(
            f"Could not load exclude dataset from {exclude_dir!r} ({exc}); skipping exclude.",
            file=sys.stderr,
        )
        return set()
    if len(ds) == 0 or "listing_id" not in ds.column_names:
        return set()
    return {int(x) for x in ds["listing_id"]}


def dataset_features() -> Features:
    return Features(
        {
            "image_1": HFImage(),
            "image_2": HFImage(),
            "listing_id": Value("int64"),
            "title": Value("string"),
            "listing_url": Value("string"),
            "shop_id": Value("int64"),
            "price": Value("string"),
            "keyword_seed": Value("string"),
        }
    )


def try_load_existing(output_dir: str) -> tuple[Optional[Dataset], set[int]]:
    """Load a Hugging Face dataset from disk if present and non-empty."""
    if not os.path.isdir(output_dir):
        return None, set()
    info_path = os.path.join(output_dir, "dataset_info.json")
    if not os.path.isfile(info_path):
        return None, set()
    try:
        ds = load_from_disk(output_dir)
    except Exception as exc:
        print(
            f"Could not load existing dataset from {output_dir!r} ({exc}); starting fresh.",
            file=sys.stderr,
        )
        return None, set()
    if len(ds) == 0:
        return None, set()
    seen = {int(x) for x in ds["listing_id"]}
    return ds, seen


def merge_and_save(
    base: Optional[Dataset],
    new_rows: list[dict[str, Any]],
    features: Features,
    output_dir: str,
) -> Dataset:
    """Save to a temp dir first, then replace output_dir.

    Hugging Face raises if you save_to_disk() over the same path a Dataset was
    loaded from (\"can't overwrite itself\"). Replacing the folder avoids that.
    """
    chunk = Dataset.from_list(new_rows, features=features)
    if base is not None and len(base) > 0:
        out = concatenate_datasets([base, chunk])
    else:
        out = chunk

    output_dir = os.path.abspath(output_dir)
    parent = os.path.dirname(output_dir) or "."
    os.makedirs(parent, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=os.path.basename(output_dir) + ".tmp_", dir=parent)
    try:
        out.save_to_disk(tmp)
        if os.path.isdir(output_dir):
            shutil.rmtree(output_dir)
        shutil.move(tmp, output_dir)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise

    return load_from_disk(output_dir)


def _env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() not in ("0", "false", "no", "")


def write_build_status(output_dir: str, row_count: int, target: int) -> None:
    """Small JSON marker so you can see at a glance if the target was reached."""
    path = os.path.join(output_dir, "build_status.json")
    payload = {
        "complete": row_count >= target,
        "rows": row_count,
        "target": target,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")


def export_metadata_sidecar(ds: Dataset, output_dir: str) -> None:
    """Write CSV/JSON of text columns only (listing_id, title, urls, etc.)."""
    drop = [c for c in ("image_1", "image_2") if c in ds.column_names]
    try:
        meta = ds.remove_columns(drop) if drop else ds
    except Exception:
        return
    csv_path = os.path.join(output_dir, "metadata.csv")
    json_path = os.path.join(output_dir, "metadata.json")
    try:
        meta.to_csv(csv_path)
    except Exception as exc:
        print(f"Could not write {csv_path}: {exc}", file=sys.stderr)
    try:
        meta.to_json(json_path)
    except Exception as exc:
        print(f"Could not write {json_path}: {exc}", file=sys.stderr)


def finalize_outputs(
    ds: Optional[Dataset],
    output_dir: str,
    target: int,
    export_metadata: bool,
) -> int:
    """Write build_status.json and optional metadata sidecars; returns row count."""
    n = len(ds) if ds is not None else 0
    write_build_status(output_dir, n, target)
    if export_metadata and ds is not None and n > 0:
        export_metadata_sidecar(ds, output_dir)
    return n


def main() -> None:
    target = int(os.environ.get("ETSY_TARGET_PAIRS", str(DEFAULT_TARGET_PAIRS)))
    output_dir = os.environ.get("ETSY_OUTPUT_DIR", DEFAULT_OUTPUT_DIR).strip() or DEFAULT_OUTPUT_DIR
    resume = _env_bool("ETSY_RESUME", True)
    checkpoint_every = max(1, int(os.environ.get("ETSY_CHECKPOINT_EVERY", str(DEFAULT_CHECKPOINT_EVERY))))

    features = dataset_features()

    existing_ds: Optional[Dataset] = None
    seen_ids: set[int] = set()
    if resume:
        existing_ds, seen_ids = try_load_existing(output_dir)

    exclude_spec = os.environ.get("ETSY_EXCLUDE_DATASET_DIR", "").strip()
    exclude_ids = load_exclude_listing_ids_many(exclude_spec) if exclude_spec else set()
    if exclude_ids:
        n_before = len(seen_ids)
        seen_ids |= exclude_ids
        added = len(seen_ids) - n_before
        parts = parse_exclude_dataset_dirs(exclude_spec)
        print(
            f"Excluded {len(exclude_ids)} listing_ids from {len(parts)} dataset(s) "
            f"({added} newly merged into seen_ids; total {len(seen_ids)}). "
            f"Sources: {', '.join(parts)}",
        )

    on_disk = len(existing_ds) if existing_ds is not None else 0
    export_metadata = _env_bool("ETSY_EXPORT_METADATA", True)

    if on_disk >= target:
        print(
            f"Already have {on_disk} pairs in {output_dir!r} (target {target}). Nothing to do.",
        )
        finalize_outputs(existing_ds, output_dir, target, export_metadata)
        print(f"Status and metadata refreshed under {output_dir!r}")
        return

    remaining = target - on_disk
    max_rounds = min(
        MAX_ROUNDS_ABSOLUTE_CAP,
        max(20_000, remaining * MAX_ROUNDS_FACTOR),
    )

    rng = random.Random()
    rng.seed()

    session = requests.Session()
    session.headers.update(_headers())

    preferred_variant = parse_image_variant()
    max_side = parse_max_image_side()
    download_workers = parse_download_workers()

    new_rows: list[dict[str, Any]] = []

    use_balanced = _env_bool("ETSY_BALANCED_KEYWORDS", False)

    def next_queue() -> list[tuple[str, int]]:
        if use_balanced:
            return build_balanced_keyword_offset_queue(rng)
        return build_keyword_offset_queue(rng)

    queue = next_queue()
    qi = 0
    rounds = 0

    pbar = tqdm(total=target, initial=on_disk, desc="Collecting pairs", unit="pair")

    def total_now() -> int:
        base_n = len(existing_ds) if existing_ds is not None else 0
        return base_n + len(new_rows)

    while rounds < max_rounds:
        if total_now() >= target:
            break
        rounds += 1
        if qi >= len(queue):
            queue = next_queue()
            qi = 0

        keywords, offset = queue[qi]
        qi += 1

        try:
            payload = fetch_active_listings(session, keywords, offset, limit=100)
        except requests.HTTPError as e:
            tqdm.write(f"HTTP error (skip): {e}")
            continue
        except requests.RequestException as e:
            tqdm.write(f"Request error (skip): {e}")
            continue

        raw_listings = payload.get("results") or []
        if not raw_listings:
            continue

        listings = enrich_listings_with_images(session, raw_listings)

        candidates: list[tuple[dict[str, Any], str, str, int, str]] = []
        for listing in listings:
            if total_now() >= target:
                break
            if not passes_filters(listing):
                continue
            lid = listing.get("listing_id")
            if lid is None:
                continue
            lid_int = int(lid)
            if lid_int in seen_ids:
                continue

            imgs = sorted_images(listing)
            if len(imgs) < 2:
                continue

            u1 = image_url_for_img(imgs[0], preferred_variant)
            u2 = image_url_for_img(imgs[1], preferred_variant)
            if not u1 or not u2:
                continue

            candidates.append((listing, u1, u2, lid_int, keywords))

        remaining_need = target - total_now()
        if remaining_need <= 0:
            continue
        if len(candidates) > remaining_need:
            candidates = candidates[:remaining_need]

        batch_rows = download_candidate_batch(
            candidates, max_side, download_workers
        )
        for row in batch_rows:
            if total_now() >= target:
                break
            lid_int = int(row["listing_id"])
            if lid_int in seen_ids:
                continue
            seen_ids.add(lid_int)
            new_rows.append(row)
            pbar.update(1)

            if len(new_rows) >= checkpoint_every:
                existing_ds = merge_and_save(
                    existing_ds, new_rows, features, output_dir
                )
                tqdm.write(
                    f"Checkpoint: saved {len(existing_ds)} pairs to {output_dir!r}",
                )
                new_rows.clear()

    pbar.close()

    if new_rows:
        existing_ds = merge_and_save(existing_ds, new_rows, features, output_dir)
        new_rows.clear()

    final_n = finalize_outputs(existing_ds, output_dir, target, export_metadata)

    if final_n < target:
        print(
            f"Warning: only have {final_n} pairs (target was {target}). "
            "Try running again later or widen keyword seeds.",
            file=sys.stderr,
        )
    else:
        print(
            f"Target reached: {final_n} pairs. See build_status.json in {output_dir!r}",
        )

    print(f"Saved dataset with {final_n} rows to {output_dir!r}")


if __name__ == "__main__":
    main()
