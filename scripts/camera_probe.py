"""scripts/camera_probe.py - Command-line diagnostic probe for camera devices.

Executes non-invasive hardware probing across indices and backends CAP_DSHOW, CAP_MSMF, CAP_ANY.
Outputs structured metadata table with measured numbers or NOT MEASURED.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

from core.camera_probe import probe_all_cameras


def format_table(results) -> str:
    headers = [
        "Index", "Backend", "Opened", "Resolution", "Prop FPS",
        "Meas FPS", "1st Frame (ms)", "Mean Luma", "Frames (5s)", "Status / Error"
    ]
    rows = []
    for r in results:
        res_str = f"{r.width}x{r.height}" if (r.width and r.height) else "NOT MEASURED"
        pfps_str = f"{r.fps:.1f}" if r.fps is not None else "NOT MEASURED"
        mfps_str = f"{r.measured_fps:.2f}" if r.measured_fps is not None else "NOT MEASURED"
        latency_str = f"{r.first_frame_ms:.1f}" if r.first_frame_ms is not None else "NOT MEASURED"
        luma_str = f"{r.mean_luma:.2f}" if r.mean_luma is not None else "NOT MEASURED"
        frames_str = str(r.frames_5s) if r.frames_5s is not None else "NOT MEASURED"
        is_ok = bool(r.opened and not r.timed_out and not r.error and (r.frames_5s or 0) > 0)
        err_str = "OK" if is_ok else (r.error or "No frames arrived")
        rows.append([
            str(r.index),
            r.backend,
            "YES" if r.opened else "NO",
            res_str,
            pfps_str,
            mfps_str,
            latency_str,
            luma_str,
            frames_str,
            err_str,
        ])

    col_widths = [len(h) for h in headers]
    for row in rows:
        for i, val in enumerate(row):
            col_widths[i] = max(col_widths[i], len(val))

    def make_line(vals):
        return "| " + " | ".join(val.ljust(col_widths[i]) for i, val in enumerate(vals)) + " |"

    sep = "|-" + "-|-".join("-" * w for w in col_widths) + "-|"
    return "\n".join([make_line(headers), sep, *[make_line(row) for row in rows]])


def main():
    parser = argparse.ArgumentParser(description="AirWrite read-only camera probe")
    parser.add_argument("--indices", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--seconds", type=float, default=5.0)
    args = parser.parse_args()

    print("=" * 100)
    print("AIRWRITE CAMERA HARDWARE PROBE (READ-ONLY)")
    print("=" * 100)
    print(f"Probing indices {args.indices} across CAP_DSHOW, CAP_MSMF, CAP_ANY ({args.seconds:.1f}s window, 5.0s open timeout)...")
    results = probe_all_cameras(indices=args.indices, open_timeout_seconds=5.0, measure_seconds=args.seconds)
    print("\n" + format_table(results) + "\n")
    print("=" * 100)
    active = [r for r in results if r.opened and not r.timed_out and not r.error and (r.frames_5s or 0) > 0]
    if active:
        print(f"SUCCESS: Found {len(active)} responsive device configuration(s).")
        for a in active:
            print(
                f" -> Index {a.index} via {a.backend} ({a.backend_name}): {a.width}x{a.height}, "
                f"prop_fps={a.fps}, meas_fps={a.measured_fps}, frames_5s={a.frames_5s}, "
                f"1st_frame={a.first_frame_ms} ms, luma={a.mean_luma}"
            )
    else:
        print("WARNING: No working camera configuration delivered frames.")


if __name__ == "__main__":
    main()
