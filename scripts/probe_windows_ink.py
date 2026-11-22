"""Probe script for Windows Ink handwriting recognition using winsdk."""
import asyncio
import csv
from pathlib import Path
import time
import winsdk.windows.foundation as foundation
import winsdk.windows.ui.input.inking as inking


async def run_probe():
    rec_container = inking.InkRecognizerContainer()
    recognizers = rec_container.get_recognizers()
    print("=== Installed Recognizer Languages ===")
    print(f"Total installed recognizers: {len(recognizers)}")
    for i, r in enumerate(recognizers):
        print(f"  [{i}] {r.name}")
    print()

    # (a) Synthetic "L" polyline
    builder = inking.InkStrokeBuilder()
    # High-density points forming an "L"
    l_points = []
    for y in range(100, 200, 5):
        l_points.append(foundation.Point(100.0, float(y)))
    for x in range(100, 160, 5):
        l_points.append(foundation.Point(float(x), 200.0))

    stroke_l = builder.create_stroke(l_points)
    container_l = inking.InkStrokeContainer()
    container_l.add_stroke(stroke_l)

    print("=== (a) Synthetic 'L' Polyline ===")
    t0 = time.perf_counter()
    results_l = await rec_container.recognize_async(container_l, inking.InkRecognitionTarget.ALL)
    lat_l = (time.perf_counter() - t0) * 1000

    print(f"Latency: {lat_l:.2f} ms")
    print(f"Results count: {len(results_l)}")
    for idx, res in enumerate(results_l):
        cands = list(res.get_text_candidates())
        print(f"  Segment {idx} candidates ({len(cands)}): {cands[:5]}")
    print()

    # (b) Recorded word from replay file
    csv_path = Path(__file__).resolve().parent.parent / "tests" / "airwrite" / "sequences" / "synthetic_velocity.csv"
    replay_points = []
    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("valid") == "1":
                    replay_points.append(foundation.Point(float(row["x"]), float(row["y"])))

    print(f"=== (b) Recorded Replay from {csv_path.name} ({len(replay_points)} points) ===")
    if replay_points:
        stroke_replay = builder.create_stroke(replay_points)
        container_replay = inking.InkStrokeContainer()
        container_replay.add_stroke(stroke_replay)

        t0 = time.perf_counter()
        results_replay = await rec_container.recognize_async(container_replay, inking.InkRecognitionTarget.ALL)
        lat_replay = (time.perf_counter() - t0) * 1000

        print(f"Latency: {lat_replay:.2f} ms")
        print(f"Results count: {len(results_replay)}")
        for idx, res in enumerate(results_replay):
            cands = list(res.get_text_candidates())
            print(f"  Segment {idx} candidates ({len(cands)}): {cands[:5]}")
    else:
        print("No replay points loaded.")


if __name__ == "__main__":
    asyncio.run(run_probe())
