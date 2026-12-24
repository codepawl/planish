"""Build `lmarena-ai/arena-webdev-preferences` pairs via shared Vite pool and render with `loupe`."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from planish.ui_features import compute_loupe_vdet

WEBDEV_DIR = REPO_ROOT / "data" / "webdev_arena"
SLICE_PATH = WEBDEV_DIR / "pairs_slice.json"
SHARED_VITE = WEBDEV_DIR / "shared_vite"
BUILT_DIR = WEBDEV_DIR / "built"
PROOFS_DIR = WEBDEV_DIR / "proofs"
MANIFEST_PATH = WEBDEV_DIR / "built_manifest.json"

ALLOWED_DEPS = {
    "react": "^19.2.0",
    "react-dom": "^19.2.0",
    "clsx": "^2.1.1",
    "tailwind-merge": "^3.4.0",
    "lucide-react": "^1.0.0",
    "framer-motion": "^12.0.0",
    "canvas-confetti": "^1.9.0",
    "react-router-dom": "^7.0.0",
    "gsap": "^3.12.0",
    "lenis": "^1.1.0",
    "zustand": "^5.0.0",
    "recharts": "^2.15.0",
}

SHARED_DEV_DEPS = {
    "@tailwindcss/vite": "^4.1.0",
    "@types/node": "^22.0.0",
    "@types/react": "^19.2.0",
    "@types/react-dom": "^19.2.0",
    "@types/canvas-confetti": "^1.9.0",
    "@vitejs/plugin-react": "^5.0.0",
    "tailwindcss": "^4.1.0",
    "typescript": "^5.9.0",
    "vite": "^7.3.0",
    "vite-plugin-singlefile": "^2.3.0",
}

KEEP_SHARED_VITE = {"node_modules", "package.json", "package-lock.json"}


def _resolve_npm() -> str:
    return "npm.cmd" if sys.platform == "win32" else "npm"


def _resolve_npx() -> str:
    return "npx.cmd" if sys.platform == "win32" else "npx"


def _resolve_loupe() -> list[str]:
    candidate = os.environ.get("LOUPE_BIN", "loupe")
    if candidate.endswith((".mjs", ".js")) and Path(candidate).exists():
        return ["node", candidate]
    return [candidate]


def ensure_shared_vite() -> None:
    SHARED_VITE.mkdir(parents=True, exist_ok=True)
    node_modules = SHARED_VITE / "node_modules"
    package_path = SHARED_VITE / "package.json"
    if node_modules.is_dir() and package_path.is_file():
        print(f"Reusing existing shared Vite pool at {SHARED_VITE}")
        return

    package_json = {
        "name": "planish-shared-vite",
        "private": True,
        "version": "0.0.0",
        "type": "module",
        "scripts": {"build": "vite build"},
        "dependencies": ALLOWED_DEPS,
        "devDependencies": SHARED_DEV_DEPS,
    }
    package_path.write_text(json.dumps(package_json, indent=2), encoding="utf-8")
    print(f"Installing shared Vite dependencies in {SHARED_VITE} (one-time)...")
    completed = subprocess.run(
        [_resolve_npm(), "install", "--no-audit", "--no-fund", "--legacy-peer-deps"],
        cwd=SHARED_VITE,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"npm install failed:\n{completed.stderr[-800:]}")
    print("Shared Vite pool ready.")


def _parse_website(raw: object) -> list[dict[str, str]]:
    payload = json.loads(raw) if isinstance(raw, str) else raw
    files = payload.get("files", []) if isinstance(payload, dict) else []
    return [entry for entry in files if isinstance(entry, dict) and "path" in entry and "content" in entry]


def _has_unsupported_deps(files: list[dict[str, str]]) -> str | None:  # house-lint-disable-line code/no-abbreviated-name -- Python built-in str type
    pkg_entry = next((entry for entry in files if entry["path"] == "package.json"), None)
    if pkg_entry is None:
        return "missing_package_json"
    try:
        pkg = json.loads(pkg_entry["content"])
    except json.JSONDecodeError:
        return "bad_package_json"
    deps = set((pkg.get("dependencies") or {}).keys())
    extra = sorted(deps - set(ALLOWED_DEPS.keys()))
    if extra:
        return f"unsupported_deps:{','.join(extra[:3])}"
    return None


def _wipe_workspace(workspace_dir: Path | None = None) -> None:
    target = workspace_dir or SHARED_VITE
    for entry in target.iterdir():
        if entry.name in KEEP_SHARED_VITE:
            continue
        if entry.is_dir():
            shutil.rmtree(entry, ignore_errors=True)
        elif entry.exists():
            entry.unlink(missing_ok=True)


def _write_app_files(files: list[dict[str, str]], workspace_dir: Path | None = None) -> None:  # house-lint-disable-line code/no-abbreviated-name -- Python built-in str type
    target = workspace_dir or SHARED_VITE
    for entry in files:
        rel_path = entry["path"].lstrip("/").replace("\\", "/")
        if rel_path == "package.json" or rel_path.startswith("node_modules/"):
            continue
        destination = (target / rel_path).resolve()
        if not str(destination).startswith(str(target.resolve())):
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(str(entry["content"]), encoding="utf-8")


def _build_one_app(
    files: list[dict[str, str]],  # house-lint-disable-line code/no-abbreviated-name -- Python built-in str type
    out_html: Path,
    workspace_dir: Path | None = None,
) -> tuple[bool, str]:
    target = workspace_dir or SHARED_VITE
    if out_html.is_file() and out_html.stat().st_size > 200:
        return True, "cached"
    _wipe_workspace(target)
    _write_app_files(files, target)
    try:
        completed = subprocess.run(
            [_resolve_npx(), "vite", "build"],
            cwd=target,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return False, "vite_timeout"
    if completed.returncode != 0:
        return False, f"vite_fail:{completed.stderr.strip()[-120:]}"
    dist_html = target / "dist" / "index.html"
    if not dist_html.is_file():
        return False, "missing_dist_html"
    out_html.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(dist_html, out_html)
    return True, "built"


def _create_worker_vite_dirs(worker_count: int) -> list[Path]:
    """Create temporary Vite worker directories sharing `shared_vite/node_modules` via junction."""
    worker_dirs: list[Path] = []
    source_modules = (SHARED_VITE / "node_modules").resolve()
    source_pkg = SHARED_VITE / "package.json"
    source_lock = SHARED_VITE / "package-lock.json"
    for worker_index in range(worker_count):
        worker_dir = WEBDEV_DIR / f"shared_vite_w{worker_index}"
        if worker_dir.exists():
            _cleanup_worker_vite_dir(worker_dir)
        worker_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_pkg, worker_dir / "package.json")
        if source_lock.is_file():
            shutil.copy2(source_lock, worker_dir / "package-lock.json")
        link_modules = worker_dir / "node_modules"
        if sys.platform == "win32":
            subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(link_modules), str(source_modules)],
                check=True,
                capture_output=True,
                text=True,
            )
        else:
            os.symlink(source_modules, link_modules, target_is_directory=True)
        worker_dirs.append(worker_dir)
    return worker_dirs


def _cleanup_worker_vite_dir(worker_dir: Path) -> None:
    link_modules = worker_dir / "node_modules"
    if link_modules.exists() or link_modules.is_symlink():
        if sys.platform == "win32":
            subprocess.run(["cmd", "/c", "rmdir", str(link_modules)], capture_output=True, text=True)
        else:
            link_modules.unlink(missing_ok=True)
    shutil.rmtree(worker_dir, ignore_errors=True)


def _render_one_loupe(
    html_path: Path,
    proof_dir: Path,
    loupe_cmd: list[str],
) -> tuple[dict[str, object] | None, Path | None, str | None]:
    desktop_png = proof_dir / "desktop-light.png"
    json_cache = proof_dir / "loupe_report.json"
    if desktop_png.exists() and json_cache.exists():
        try:
            return json.loads(json_cache.read_text(encoding="utf-8")), desktop_png, None
        except json.JSONDecodeError:
            pass

    proof_dir.mkdir(parents=True, exist_ok=True)
    command = [
        *loupe_cmd,
        "--file",
        str(html_path),
        "--no-crawl",
        "--viewports",
        "desktop",
        "--proof",
        str(proof_dir),
        "--themes",
        "light",
        "--dpr",
        "1",
        "--wait",
        "800",
        "--format",
        "json",
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=50,
        )
    except subprocess.TimeoutExpired:
        return None, None, "timeout"
    raw = completed.stdout.strip()
    if not raw:
        return None, None, f"empty_stdout:{completed.stderr[:100]}"
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as error:
        return None, None, f"json_error:{error}"
    json_cache.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if not desktop_png.exists():
        return payload, None, "missing_png"
    return payload, desktop_png, None


def main() -> None:
    parser = argparse.ArgumentParser(description="Build arena-webdev-preferences pairs and render with loupe.")
    parser.add_argument(
        "--target-pairs",
        type=int,
        default=0,
        help="Maximum built pairs (0 builds all eligible pairs in pairs slice).",
    )
    parser.add_argument("--slice-path", type=str, default="", help="Optional input pairs slice JSON path.")
    parser.add_argument("--manifest-path", type=str, default="", help="Optional output manifest JSON path.")
    parser.add_argument("--build-workers", type=int, default=1, help="Parallel Vite build workers (1..4).")
    args = parser.parse_args()

    slice_path = Path(args.slice_path) if args.slice_path else SLICE_PATH
    manifest_path = Path(args.manifest_path) if args.manifest_path else MANIFEST_PATH
    build_workers = max(1, min(4, int(args.build_workers)))

    if not slice_path.is_file():
        raise FileNotFoundError(f"Run phase2b_fetch_data.py first: {slice_path}")

    ensure_shared_vite()
    BUILT_DIR.mkdir(parents=True, exist_ok=True)
    PROOFS_DIR.mkdir(parents=True, exist_ok=True)

    rows = json.loads(slice_path.read_text(encoding="utf-8"))
    target_pairs = args.target_pairs if args.target_pairs > 0 else len(rows)
    eligible_entries: list[tuple[int, dict[str, object], list[dict[str, str]], list[dict[str, str]]]] = []
    skipped_deps = 0
    for pair_index, row in enumerate(rows):
        files_a = _parse_website(row["website_a"])
        files_b = _parse_website(row["website_b"])
        reason_a = _has_unsupported_deps(files_a)
        reason_b = _has_unsupported_deps(files_b)
        if reason_a or reason_b:
            skipped_deps += 1
            continue
        eligible_entries.append((pair_index, row, files_a, files_b))

    built_pairs: list[dict[str, object]] = []
    failed_builds = 0
    t_start = time.perf_counter()

    if build_workers == 1:
        for pair_index, row, files_a, files_b in eligible_entries:
            if len(built_pairs) >= target_pairs:
                break
            out_a = BUILT_DIR / f"{pair_index:03d}_a.html"
            out_b = BUILT_DIR / f"{pair_index:03d}_b.html"
            ok_a, status_a = _build_one_app(files_a, out_a)
            if not ok_a:
                failed_builds += 1
                print(f"  pair {pair_index:03d} A failed: {status_a}")
                continue
            ok_b, status_b = _build_one_app(files_b, out_b)
            if not ok_b:
                failed_builds += 1
                print(f"  pair {pair_index:03d} B failed: {status_b}")
                continue
            built_pairs.append(
                {
                    "pair_index": pair_index,
                    "id": str(row["id"]),
                    "session_id": str(row["session_id"]),
                    "category": str(row["category"]),
                    "winner": str(row["winner"]),
                    "model_a": str(row["model_a"]),
                    "model_b": str(row["model_b"]),
                    "html_a": str(out_a),
                    "html_b": str(out_b),
                }
            )
            if len(built_pairs) % 25 == 0:
                print(
                    f"  built {len(built_pairs)}/{target_pairs} pairs "
                    f"(skipped_deps={skipped_deps}, failed={failed_builds}, {time.perf_counter() - t_start:.1f}s)"
                )
    else:
        import queue

        work_slice = eligible_entries[:target_pairs] if args.target_pairs > 0 else eligible_entries
        worker_dirs = _create_worker_vite_dirs(build_workers)
        dir_pool: queue.Queue[Path] = queue.Queue()
        for worker_dir in worker_dirs:
            dir_pool.put(worker_dir)

        def _build_pair_task(entry: tuple[int, dict[str, object], list[dict[str, str]], list[dict[str, str]]]) -> tuple[int, dict[str, object] | None, str | None]:  # house-lint-disable-line code/no-abbreviated-name -- Python built-in str type
            pair_index, row, files_a, files_b = entry
            out_a = BUILT_DIR / f"{pair_index:03d}_a.html"
            out_b = BUILT_DIR / f"{pair_index:03d}_b.html"
            if out_a.is_file() and out_a.stat().st_size > 200 and out_b.is_file() and out_b.stat().st_size > 200:
                return pair_index, {
                    "pair_index": pair_index,
                    "id": str(row["id"]),
                    "session_id": str(row["session_id"]),
                    "category": str(row["category"]),
                    "winner": str(row["winner"]),
                    "model_a": str(row["model_a"]),
                    "model_b": str(row["model_b"]),
                    "html_a": str(out_a),
                    "html_b": str(out_b),
                }, None
            assigned_dir = dir_pool.get()
            try:
                ok_a, status_a = _build_one_app(files_a, out_a, assigned_dir)
                if not ok_a:
                    return pair_index, None, f"A:{status_a}"
                ok_b, status_b = _build_one_app(files_b, out_b, assigned_dir)
                if not ok_b:
                    return pair_index, None, f"B:{status_b}"
                return pair_index, {
                    "pair_index": pair_index,
                    "id": str(row["id"]),
                    "session_id": str(row["session_id"]),
                    "category": str(row["category"]),
                    "winner": str(row["winner"]),
                    "model_a": str(row["model_a"]),
                    "model_b": str(row["model_b"]),
                    "html_a": str(out_a),
                    "html_b": str(out_b),
                }, None
            finally:
                dir_pool.put(assigned_dir)

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=build_workers) as executor:
                futures = [executor.submit(_build_pair_task, entry) for entry in work_slice]
                done_count = 0
                for future in concurrent.futures.as_completed(futures):
                    pair_index, pair_record, fail_reason = future.result()
                    done_count += 1
                    if pair_record is not None:
                        built_pairs.append(pair_record)
                    else:
                        failed_builds += 1
                        if failed_builds <= 25:
                            print(f"  pair {pair_index:03d} failed: {fail_reason}")
                    if done_count % 50 == 0 or done_count == len(work_slice):
                        print(
                            f"  build progress {done_count}/{len(work_slice)} "
                            f"(built={len(built_pairs)}, failed={failed_builds}, {time.perf_counter() - t_start:.1f}s)"
                        )
        finally:
            for worker_dir in worker_dirs:
                _cleanup_worker_vite_dir(worker_dir)
        built_pairs.sort(key=lambda item: int(item["pair_index"]))

    eligible_total = len(built_pairs) + failed_builds
    yield_pct = 100.0 * len(built_pairs) / max(1, eligible_total)
    print(
        f"Build summary: built_pairs={len(built_pairs)}, skipped_deps={skipped_deps}, "
        f"failed_builds={failed_builds}, eligible_yield={yield_pct:.1f}%"
    )

    loupe_cmd = _resolve_loupe()
    jobs: list[tuple[int, str, Path, Path]] = []
    for pair in built_pairs:
        idx_num = int(pair["pair_index"])
        jobs.append((idx_num, "a", Path(str(pair["html_a"])), PROOFS_DIR / f"{idx_num:03d}_a"))
        jobs.append((idx_num, "b", Path(str(pair["html_b"])), PROOFS_DIR / f"{idx_num:03d}_b"))

    rendered: dict[tuple[int, str], dict[str, object]] = {}
    errors = 0
    blanks = 0
    t_render = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        future_map = {
            executor.submit(_render_one_loupe, html_path, proof_dir, loupe_cmd): (idx_num, side, proof_dir)
            for idx_num, side, html_path, proof_dir in jobs
        }
        completed_count = 0
        for future in concurrent.futures.as_completed(future_map):
            idx_num, side, proof_dir = future_map[future]
            payload, png_path, err = future.result()
            completed_count += 1
            if completed_count % 25 == 0:
                print(f"  loupe rendered {completed_count}/{len(jobs)} ({time.perf_counter() - t_render:.1f}s)")
            if err is not None or payload is None or png_path is None:
                errors += 1
                continue
            with Image.open(png_path) as raw_image:
                rgb_array = np.asarray(raw_image.convert("RGB"), dtype=np.float32)
            if float(np.std(rgb_array)) < 3.0:
                blanks += 1
                continue
            craft = compute_loupe_vdet(payload)
            rendered[(idx_num, side)] = {
                "png_path": str(png_path),
                "v_det": float(craft["v_det"]),
                "n_findings": int(craft["n_findings"]),
                "passed": bool(craft["passed"]),
            }

    usable_pairs: list[dict[str, object]] = []
    craft_matched_count = 0
    for pair in built_pairs:
        idx_num = int(pair["pair_index"])
        info_a = rendered.get((idx_num, "a"))
        info_b = rendered.get((idx_num, "b"))
        if info_a is None or info_b is None:
            continue
        is_craft_matched = abs(float(info_a["v_det"]) - float(info_b["v_det"])) <= 0.10 and min(
            float(info_a["v_det"]), float(info_b["v_det"])
        ) >= 0.70
        if is_craft_matched:
            craft_matched_count += 1
        usable_pairs.append({**pair, "a": info_a, "b": info_b, "craft_matched": is_craft_matched})

    manifest = {
        "rows_in_slice": len(rows),
        "skipped_deps": skipped_deps,
        "failed_builds": failed_builds,
        "built_pairs": len(built_pairs),
        "eligible_yield_pct": round(yield_pct, 2),
        "render_errors": errors,
        "render_blanks": blanks,
        "usable_pairs": len(usable_pairs),
        "craft_matched_pairs": craft_matched_count,
        "pairs": usable_pairs,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"Manifest saved to {manifest_path}: usable_pairs={len(usable_pairs)}, "
        f"craft_matched={craft_matched_count}, errors={errors}, blanks={blanks}"
    )


if __name__ == "__main__":
    main()
