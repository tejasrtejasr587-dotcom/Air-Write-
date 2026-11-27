"""scripts/dataset_dashboard.py - Print dataset QC, counts, and coverage heatmap report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.dataset.config import load_dataset_config
from core.dataset.qc import compute_dataset_dashboard


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AirWrite Dataset Dashboard & QC Report")
    parser.add_argument("--data-root", type=Path, help="Dataset root directory override")
    parser.add_argument("--config", type=Path, help="Optional DatasetConfig JSON path")
    parser.add_argument("--exclude-synthetic", action="store_true", help="Exclude SYNTHETIC sessions")
    parser.add_argument("--json", action="store_true", help="Output JSON")
    args = parser.parse_args(argv)

    cfg = load_dataset_config(args.config)
    dash = compute_dataset_dashboard(
        data_root=args.data_root,
        config=cfg,
        include_synthetic=not args.exclude_synthetic,
    )
    if args.json:
        print(json.dumps(dash, indent=2, ensure_ascii=False))
    else:
        t = dash["totals"]
        q = dash["data_quality"]
        print(f"AirWrite Dataset Dashboard ({dash['data_root']})")
        print(
            f"Writers: {t['writers']} | Sessions: {t['sessions']} "
            f"(real={t['real_sessions']}, SYNTHETIC={t['synthetic_sessions']}) | Samples: {t['samples']}"
        )
        print(
            f"Quality: valid={q['tracking_valid_pct']}% | fps_flagged={q['fps_flagged_pct']}% | "
            f"qc_flagged={q['qc_flagged_pct']}% | flags={q['flag_breakdown']}"
        )
        print(f"Counts by class: {dash['counts_by_class']}")
        print(f"Counts by condition: {dash['counts_by_condition']}")
        print(f"Letter heatmap (in text): {dash['coverage_heatmap']['letters_in_text']}")
        print(f"Common bigrams heatmap: {dash['coverage_heatmap']['common_bigrams']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
