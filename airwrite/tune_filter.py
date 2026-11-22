"""Measure jitter and spatial lag on timestamped CSV sequences.

Columns: t,x,y,valid,target_x,target_y (seconds, canvas pixels). Ground truth is
mandatory. Stationary targets measure centered RMS jitter; constant-velocity
targets measure signed along-motion spatial lag. Invalid samples reset filtering.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
from .config import Config
from .filters import OneEuro2D


def measure_sequence(path: str | Path, config: Config) -> dict:
    filter_ = OneEuro2D(config)
    times, inputs, outputs, targets = [], [], [], []
    start = last = None
    with Path(path).open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if int(row.get("valid", "1")) == 0:
                filter_.reset()
                start = None
                continue
            try:
                t, x, y, tx, ty = (float(row[k]) for k in ("t", "x", "y", "target_x", "target_y"))
            except (ValueError, KeyError) as exc:
                raise ValueError(f"{path}: valid rows need numeric t,x,y,target_x,target_y; ground truth is not inferred") from exc
            if not np.isfinite([t, x, y, tx, ty]).all() or (last is not None and t <= last):
                raise ValueError(f"{path}: samples must be finite and timestamps strictly increasing")
            if last is not None and (t - last) * 1000 > config.stale_ms:
                filter_.reset()
                start = None
            last = t
            if start is None:
                start = t
            filtered = filter_.update((x, y), t)
            if t - start >= config.tuning_warmup_seconds:
                times.append(t)
                inputs.append((x, y))
                outputs.append(filtered)
                targets.append((tx, ty))
    if len(times) < 2:
        raise ValueError(f"{path}: need at least two samples after warm-up")
    raw, filtered, truth = map(np.asarray, (inputs, outputs, targets))
    result = {"sequence": Path(path).name, "beta": config.beta, "samples": len(times)}
    if np.allclose(truth, truth[0], rtol=0, atol=1e-8):
        er, ef = raw - truth, filtered - truth
        jr = float(np.sqrt(np.mean(np.sum((er - er.mean(axis=0)) ** 2, axis=1))))
        jf = float(np.sqrt(np.mean(np.sum((ef - ef.mean(axis=0)) ** 2, axis=1))))
        if jr == 0:
            raise ValueError(f"{path}: zero input jitter cannot measure percentage reduction")
        result.update(kind="stationary", input_jitter_px=jr, output_jitter_px=jf,
                      jitter_reduction_percent=100 * (1 - jf / jr))
    else:
        velocity = (truth[-1] - truth[0]) / (times[-1] - times[0])
        prediction = truth[0] + (np.asarray(times) - times[0])[:, None] * velocity
        speed = float(np.linalg.norm(velocity))
        if speed == 0 or not np.allclose(truth, prediction, rtol=0, atol=1e-5):
            raise ValueError(f"{path}: lag measurement needs known constant-velocity ground truth")
        lag = np.sum((truth - filtered) * (velocity / speed), axis=1)
        result.update(kind="constant_velocity", speed_px_per_second=speed,
                      lag_px=float(np.mean(lag)), lag_p95_px=float(np.percentile(lag, 95)),
                      rmse_px=float(np.sqrt(np.mean(np.sum((truth - filtered) ** 2, axis=1)))))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequences", type=Path, nargs="*", help="CSV recordings with known ground truth")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--beta", type=float, nargs="+")
    parser.add_argument("--json", type=Path, help="Write exact measured results")
    args = parser.parse_args(argv)
    config = Config.load(args.config) if args.config else Config()
    paths = args.sequences or sorted((Path(__file__).resolve().parents[1] / "tests" / "airwrite" / "sequences").glob("*.csv"))
    if not paths:
        parser.error("No sequence files found")
    results = []
    try:
        for beta in args.beta or config.tuning_betas:
            candidate = replace(config, beta=beta).validate()
            for path in paths:
                m = measure_sequence(path, candidate)
                results.append(m)
                if m["kind"] == "stationary":
                    print(f"{path.name} beta={beta:g}: jitter {m['input_jitter_px']:.6f} -> "
                          f"{m['output_jitter_px']:.6f} px; reduction {m['jitter_reduction_percent']:.6f}%")
                else:
                    print(f"{path.name} beta={beta:g}: mean lag {m['lag_px']:.6f} px; "
                          f"p95 lag {m['lag_p95_px']:.6f} px; RMSE {m['rmse_px']:.6f} px")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
