#!/usr/bin/env python3
"""Where the CPU spends one decode step: top python frames inside and between steps."""
import collections
import gzip
import json
import sys

STEP = "gpu/model_runner.py(1827): execute_model"

events = json.load(gzip.open(sys.argv[1]))["traceEvents"]
cpu = [e for e in events if e.get("ph") == "X" and e.get("cat") in ("python_function", "cpu_op", "user_annotation")]
steps = sorted((e for e in cpu if e["name"].endswith(STEP)), key=lambda e: e["ts"])
tid = steps[0]["tid"]
cpu = [e for e in cpu if e["tid"] == tid]
n = len(steps) - 1
inside, between = collections.Counter(), collections.Counter()
for i in range(n):
    a, b = steps[i], steps[i + 1]
    a_end = a["ts"] + a["dur"]
    for e in cpu:
        if a["ts"] <= e["ts"] < a_end:
            inside[e["name"][-90:]] += e["dur"]
        elif a_end <= e["ts"] < b["ts"]:
            between[e["name"][-90:]] += e["dur"]
for title, counter in (("inside execute_model", inside), ("between steps", between)):
    print(f"== {title}")
    for name, total in counter.most_common(int(sys.argv[2]) if len(sys.argv) > 2 else 25):
        print(f"{total / n / 1e3:7.3f} ms  {name}")
