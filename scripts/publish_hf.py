"""Upload trained planish checkpoints and model card to Hugging Face Hub.

Usage (once Phase 1/2 produces real trained checkpoint files):
    uv run --no-project --with huggingface-hub python scripts/publish_hf.py --dir artifacts/hf_release --repo codepawl/planish
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main() -> int:
    parser = argparse.ArgumentParser(description="Publish trained planish weights to Hugging Face Hub.")
    parser.add_argument("--dir", required=True, help="Local directory containing weights and README.md model card.")
    parser.add_argument("--repo", default="codepawl/planish", help="Target HF model repository ID.")
    parser.add_argument("--private", action="store_true", help="Create repo as private.")
    parser.add_argument("--dry-run", action="store_true", help="Validate files without uploading.")
    args = parser.parse_args()

    release_dir = Path(args.dir).resolve()
    if not release_dir.is_dir():
        print(f"ERROR: release directory not found: {release_dir}")
        return 1
    files = sorted(path for path in release_dir.rglob("*") if path.is_file())
    if not files:
        print(f"ERROR: release directory is empty (refusing to publish empty HF repo): {release_dir}")
        return 1

    card_path = release_dir / "README.md"
    if not card_path.is_file():
        print("ERROR: missing README.md model card in release directory (copy docs/model-card.md first).")
        return 1

    print(f"Prepared {len(files)} file(s) for {args.repo}:")
    for file_path in files:
        print(f"  - {file_path.relative_to(release_dir)} ({file_path.stat().st_size} bytes)")

    if args.dry_run:
        print("Dry run complete. Nothing uploaded.")
        return 0

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=args.repo, repo_type="model", private=args.private, exist_ok=True)
    api.upload_folder(repo_id=args.repo, folder_path=str(release_dir), repo_type="model")
    print(f"Uploaded to https://huggingface.co/{args.repo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
