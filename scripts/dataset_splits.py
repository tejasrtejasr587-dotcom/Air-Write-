"""scripts/dataset_splits.py - Generate deterministic leak-free dataset split manifest."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.dataset.config import load_dataset_config
from core.dataset.splits import create_split_manifest, save_split_manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate deterministic leak-free AirWrite dataset split manifest")
    parser.add_argument("--data-root", type=Path, help="Dataset root directory")
    parser.add_argument("--config", type=Path, help="Optional DatasetConfig JSON path")
    parser.add_argument("--mode", choices=["personal", "multi_writer"], default="personal")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--writer-id", help="Writer ID for personal split")
    parser.add_argument("--out", type=Path, help="Output split_manifest.json path")
    parser.add_argument("--allow-shared-prompts", action="store_true", help="Do not fail on shared WORD/SENTENCE text")
    args = parser.parse_args(argv)

    cfg = load_dataset_config(args.config)
    manifest = create_split_manifest(
        data_root=args.data_root,
        mode=args.mode,
        seed=args.seed,
        writer_id=args.writer_id,
        dataset_config=cfg,
        enforce_prompt_disjoint=not args.allow_shared_prompts,
    )
    if args.out is not None:
        save_split_manifest(manifest, args.out)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
