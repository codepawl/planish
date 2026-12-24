"""Fetch and audit slices of `lmarena-ai/arena-webdev-preferences` and `purvanshi/TASTE`."""

from __future__ import annotations

import argparse
import collections
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[2]
WEBDEV_DIR = REPO_ROOT / "data" / "webdev_arena"
TASTE_DIR = REPO_ROOT / "data" / "taste"


def _fetch_json(url: str, timeout: int = 45, max_retries: int = 4) -> dict[str, object]:
    backoff_seconds = (2, 5, 10, 20)
    last_error: Exception | None = None
    for attempt in range(max_retries):
        request = urllib.request.Request(url, headers={"User-Agent": "planish-research/0.1"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as error:
            last_error = error
            if attempt + 1 < max_retries:
                delay = backoff_seconds[min(attempt, len(backoff_seconds) - 1)]
                print(f"  RETRY {attempt + 1}/{max_retries} in {delay}s after error: {error}")
                time.sleep(delay)
    raise RuntimeError(f"Failed after {max_retries} attempts for {url}: {last_error}")


def fetch_webdev_slice(target_rows: int = 480, out_slice: Path | None = None) -> Path:
    WEBDEV_DIR.mkdir(parents=True, exist_ok=True)
    default_slice = WEBDEV_DIR / "pairs_slice.json"
    slice_path = Path(out_slice) if out_slice is not None else default_slice
    collected: list[dict[str, object]] = []
    if slice_path.exists():
        collected = json.loads(slice_path.read_text(encoding="utf-8"))
        if len(collected) >= target_rows:
            print(f"Loaded cached {len(collected)} webdev rows from {slice_path}")
            return slice_path
        print(f"Resuming from {len(collected)} cached webdev rows in {slice_path}")
    elif slice_path != default_slice and default_slice.exists():
        collected = json.loads(default_slice.read_text(encoding="utf-8"))
        print(f"Seeded {len(collected)} rows from {default_slice} into {slice_path}")

    seen_ids = {str(item["id"]) for item in collected}
    initial_count = len(collected)
    last_saved_count = initial_count
    offset = 0
    page_size = 100
    max_offset = 6390
    skipped_ties = 0
    skipped_duplicates = 0

    while len(collected) < target_rows and offset < max_offset:
        active_length = page_size
        payload: dict[str, object] | None = None
        for length_try in (active_length, 50, 25):
            query = urllib.parse.urlencode(
                {
                    "dataset": "lmarena-ai/arena-webdev-preferences",
                    "config": "default",
                    "split": "train",
                    "offset": str(offset),
                    "length": str(length_try),
                }
            )
            url = f"https://datasets-server.huggingface.co/rows?{query}"
            print(f"Fetching webdev rows offset={offset} length={length_try} (collected={len(collected)}/{target_rows})...")
            try:
                payload = _fetch_json(url, timeout=45, max_retries=4)
                active_length = length_try
                break
            except Exception as error:
                print(f"  WARN page failed at offset={offset} length={length_try}: {error}")
        if payload is None:
            print(f"  STOP unable to fetch offset={offset}, saving partial progress.")
            break
        rows = payload.get("rows", [])
        if not rows:
            break
        for wrapper in rows:
            row = wrapper.get("row", {})
            row_id = str(row.get("id", f"row_{offset}"))
            if row_id in seen_ids:
                skipped_duplicates += 1
                continue
            winner = str(row.get("winner", "")).strip()
            if winner not in ("model_a", "model_b"):
                skipped_ties += 1
                continue
            website_a_raw = row.get("website_a")
            website_b_raw = row.get("website_b")
            if not website_a_raw or not website_b_raw:
                continue
            seen_ids.add(row_id)
            collected.append(
                {
                    "id": row_id,
                    "session_id": str(row.get("session_id", f"sess_{offset}")),
                    "category": str(row.get("category", "")),
                    "language": str(row.get("language", "")),
                    "winner": winner,
                    "model_a": str(row.get("model_a", "")),
                    "model_b": str(row.get("model_b", "")),
                    "website_a": website_a_raw,
                    "website_b": website_b_raw,
                }
            )
            if len(collected) >= target_rows:
                break
        if len(collected) - last_saved_count >= 200:
            slice_path.parent.mkdir(parents=True, exist_ok=True)
            slice_path.write_text(json.dumps(collected), encoding="utf-8")
            last_saved_count = len(collected)
            print(f"  Checkpoint saved: {len(collected)} rows -> {slice_path}")
        offset += active_length
        time.sleep(0.2)

    slice_path.parent.mkdir(parents=True, exist_ok=True)
    slice_path.write_text(json.dumps(collected), encoding="utf-8")
    print(
        f"Saved {len(collected)} non-tie webdev pairs "
        f"(new={len(collected) - initial_count}, skipped_ties={skipped_ties}, "
        f"skipped_dupes={skipped_duplicates}) to {slice_path}"
    )
    return slice_path


def audit_webdev_deps(slice_path: Path) -> None:
    rows = json.loads(slice_path.read_text(encoding="utf-8"))
    dep_counts: collections.Counter[str] = collections.Counter()
    dev_dep_counts: collections.Counter[str] = collections.Counter()
    total_apps = 0
    categories: collections.Counter[str] = collections.Counter()

    for row in rows:
        categories[str(row.get("category", ""))] += 1
        for side in ("website_a", "website_b"):
            raw = row[side]
            website_payload = json.loads(raw) if isinstance(raw, str) else raw
            files = website_payload.get("files", [])
            pkg_file = next((entry for entry in files if entry.get("path") == "package.json"), None)
            if pkg_file is None:
                continue
            total_apps += 1
            try:
                pkg = json.loads(pkg_file["content"])
            except json.JSONDecodeError:
                continue
            for name in (pkg.get("dependencies") or {}).keys():
                dep_counts[name] += 1
            for name in (pkg.get("devDependencies") or {}).keys():
                dev_dep_counts[name] += 1

    print(f"Webdev audit: {len(rows)} pairs, {total_apps} apps with package.json")
    print("Categories:", categories.most_common(10))
    print("Top runtime deps:", dep_counts.most_common(20))
    print("Top dev deps:", dev_dep_counts.most_common(15))


def fetch_taste_images() -> None:
    TASTE_DIR.mkdir(parents=True, exist_ok=True)
    parquet_path = Path(
        hf_hub_download(
            repo_id="purvanshi/TASTE",
            filename="rankings_with_images.parquet",
            repo_type="dataset",
        )
    )
    frame = pd.read_parquet(parquet_path)
    unique_paths = sorted(set(str(path) for path in frame["image_path"].dropna().unique()))
    print(f"TASTE rankings_with_images: rows={len(frame)}, evaluators={frame['evaluator_id'].nunique()}, unique_images={len(unique_paths)}, cols={list(frame.columns)}")
    out_images = TASTE_DIR / "images"
    out_images.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    failed = 0
    for image_rel in unique_paths:
        target = TASTE_DIR / image_rel
        if target.is_file() and target.stat().st_size > 100:
            downloaded += 1
            continue
        try:
            cached = Path(
                hf_hub_download(
                    repo_id="purvanshi/TASTE",
                    filename=image_rel,
                    repo_type="dataset",
                )
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(cached.read_bytes())
            downloaded += 1
        except Exception as error:
            failed += 1
            if failed <= 5:
                print(f"  WARN failed {image_rel}: {error}")
    print(f"TASTE images ready: downloaded={downloaded}, failed={failed}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch slices of arena-webdev-preferences and TASTE.")
    parser.add_argument("--target-rows", type=int, default=480, help="Target non-tie webdev rows to collect.")
    parser.add_argument("--out-slice", type=str, default="", help="Optional output JSON path for fetched slice.")
    parser.add_argument("--skip-taste", action="store_true", help="Skip fetching TASTE images.")
    args = parser.parse_args()

    out_slice = Path(args.out_slice) if args.out_slice else None
    slice_path = fetch_webdev_slice(target_rows=args.target_rows, out_slice=out_slice)
    audit_webdev_deps(slice_path)
    if not args.skip_taste:
        fetch_taste_images()


if __name__ == "__main__":
    main()
