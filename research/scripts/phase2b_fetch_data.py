"""Fetch and audit slices of `lmarena-ai/arena-webdev-preferences` and `purvanshi/TASTE`."""

from __future__ import annotations

import collections
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[2]
WEBDEV_DIR = REPO_ROOT / "data" / "webdev_arena"
TASTE_DIR = REPO_ROOT / "data" / "taste"


def _fetch_json(url: str, timeout: int = 30) -> dict[str, object]:
    request = urllib.request.Request(url, headers={"User-Agent": "planish-research/0.1"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def fetch_webdev_slice(target_rows: int = 120) -> Path:
    WEBDEV_DIR.mkdir(parents=True, exist_ok=True)
    slice_path = WEBDEV_DIR / "pairs_slice.json"
    if slice_path.exists():
        existing = json.loads(slice_path.read_text(encoding="utf-8"))
        if len(existing) >= target_rows:
            print(f"Loaded cached {len(existing)} webdev rows from {slice_path}")
            return slice_path

    collected: list[dict[str, object]] = []
    offset = 0
    page_size = 20
    skipped_ties = 0

    while len(collected) < target_rows and offset < 600:
        query = urllib.parse.urlencode(
            {
                "dataset": "lmarena-ai/arena-webdev-preferences",
                "config": "default",
                "split": "train",
                "offset": str(offset),
                "length": str(page_size),
            }
        )
        url = f"https://datasets-server.huggingface.co/rows?{query}"
        print(f"Fetching webdev rows offset={offset} length={page_size}...")
        payload = _fetch_json(url, timeout=45)
        rows = payload.get("rows", [])
        if not rows:
            break
        for wrapper in rows:
            row = wrapper.get("row", {})
            winner = str(row.get("winner", "")).strip()
            if winner not in ("model_a", "model_b"):
                skipped_ties += 1
                continue
            website_a_raw = row.get("website_a")
            website_b_raw = row.get("website_b")
            if not website_a_raw or not website_b_raw:
                continue
            collected.append(
                {
                    "id": str(row.get("id", f"row_{offset}")),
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
        offset += page_size

    slice_path.write_text(json.dumps(collected), encoding="utf-8")
    print(f"Saved {len(collected)} non-tie webdev pairs (skipped_ties={skipped_ties}) to {slice_path}")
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
    slice_path = fetch_webdev_slice(target_rows=120)
    audit_webdev_deps(slice_path)
    fetch_taste_images()


if __name__ == "__main__":
    main()
