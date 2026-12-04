"""Torch-profile a decode window of an OpenAI-compatible vLLM server started with --profiler-config.

python3 profile_decode.py --url http://127.0.0.1:8012 --streams 16 --tokens 96
"""

import argparse
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def post(url, path, body=None):
    req = urllib.request.Request(url + path, json.dumps(body or {}).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return r.read()


def gen(url, model, tokens, i):
    body = {"model": model, "prompt": f"Story {i}: once upon a time", "max_tokens": tokens,
            "min_tokens": tokens, "temperature": 0.7}
    return post(url, "/v1/completions", body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8012")
    ap.add_argument("--model", default="Qwen4-35B-A3B")
    ap.add_argument("--streams", type=int, default=1)
    ap.add_argument("--tokens", type=int, default=96)
    a = ap.parse_args()
    gen(a.url, a.model, 16, 0)
    post(a.url, "/start_profile")
    with ThreadPoolExecutor(a.streams) as ex:
        list(ex.map(lambda i: gen(a.url, a.model, a.tokens, i), range(a.streams)))
    post(a.url, "/stop_profile")
    print("profiled", a.streams, "streams x", a.tokens, "tokens")


if __name__ == "__main__":
    main()
