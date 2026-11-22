"""Deterministic SYNTHETIC fixtures, not webcam recordings or hardware benchmarks."""
import csv
from pathlib import Path
import numpy as np


def main():
    rng = np.random.default_rng(20261117)
    timestamps = np.r_[0, np.cumsum(rng.uniform(0.028, 0.038, 299))]
    still = np.tile([400.0, 300.0], (len(timestamps), 1))
    moving = np.column_stack((100 + 70 * timestamps, 100 + 25 * timestamps))
    path = Path(__file__).with_name("sequences")
    path.mkdir(exist_ok=True)
    for name, truth, samples in (
        ("synthetic_stationary", still, still + rng.normal(0, 1.5, still.shape)),
        ("synthetic_velocity", moving, moving),
    ):
        with (path / (name + ".csv")).open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["t", "x", "y", "valid", "target_x", "target_y"])
            for t, point, target in zip(timestamps, samples, truth):
                writer.writerow([f"{t:.9f}", *[f"{v:.9f}" for v in point], 1, *[f"{v:.9f}" for v in target]])


if __name__ == "__main__":
    main()
