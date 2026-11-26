"""scripts/dataset_card.py - Report measured statistics strictly from stored dataset files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.dataset.card import compute_dataset_card, format_dataset_card
from core.dataset.config import load_dataset_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AirWrite Dataset Card (computed from stored sessions only)")
    parser.add_argument("--data-root", type=Path, help="Override configured dataset root directory")
    parser.add_argument("--config", type=Path, help="Optional DatasetConfig JSON path")
    parser.add_argument("--exclude-synthetic", action="store_true", help="Exclude SYNTHETIC sessions from counts")
    parser.add_argument("--json", action="store_true", help="Print JSON output")
    args = parser.parse_args(argv)

    cfg = load_dataset_config(args.config)
    card = compute_dataset_card(
        data_root=args.data_root,
        config=cfg,
        include_synthetic=not args.exclude_synthetic,
    )
    if args.json:
        print(json.dumps(card, indent=2, ensure_ascii=False))
    else:
        print(format_dataset_card(card))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
