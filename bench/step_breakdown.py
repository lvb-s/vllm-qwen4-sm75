#!/usr/bin/env python3
"""Per-step GPU time breakdown of a vLLM torch profiler trace (one rank)."""
import collections
import gzip
import json
import sys

STEP = "gpu/model_runner.py(1827): execute_model"

events = json.load(gzip.open(sys.argv[1]))["traceEvents"]
steps = sorted((e for e in events if e.get("name", "").endswith(STEP)), key=lambda e: e["ts"])
start, end = steps[0]["ts"], steps[-1]["ts"] + steps[-1]["dur"]
kernels = [e for e in events if e.get("cat") == "kernel" and start <= e["ts"] <= end]
n = len(steps)
print(f"steps {n}  wall/step {(end - start) / n / 1e3:.2f} ms  "
      f"gpu busy/step {sum(e['dur'] for e in kernels) / n / 1e3:.2f} ms  "
      f"execute_model/step {sum(e['dur'] for e in steps) / n / 1e3:.2f} ms")
gaps = sorted(steps[i + 1]["ts"] - steps[i]["ts"] - steps[i]["dur"] for i in range(n - 1))
print(f"gap between steps median {gaps[len(gaps) // 2] / 1e3:.2f} ms")
by_name = collections.Counter()
for e in kernels:
    by_name[e["name"][:100]] += e["dur"]
for name, total in by_name.most_common(int(sys.argv[2]) if len(sys.argv) > 2 else 20):
    print(f"{total / n / 1e3:7.3f} ms  {name}")
