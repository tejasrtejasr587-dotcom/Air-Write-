"""PYTHONPATH=. python tests/benchmark_state.py; synthetic workload, not camera FPS."""
import json
import statistics
import time
import numpy as np
from airwrite.config import Config
from airwrite.web import WebRuntime

r = WebRuntime(Config())
c = r.session.canvas
for i in range(20):
    c.start()
    for j in range(32):
        c.append((30+i*35+j, 200+15*np.sin(j/4)))
    c.end()
c.start()
c.append((810, 215))
r.frame = np.random.default_rng(42).integers(0, 256, (480,640,3), dtype=np.uint8)
r.enabled = True
s = r.snapshot()
times = []
for i in range(100):
    t = time.perf_counter()
    s = r.snapshot(s['ink_revision']) if 'ink_revision' in s else r.snapshot()
    payload = json.dumps(s).encode()
    times.append((time.perf_counter()-t)*1000)
print('Median snapshot+JSON ms:', round(statistics.median(times), 3), 'bytes:', len(payload))
