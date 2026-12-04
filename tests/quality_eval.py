"""Task-level quality eval: `run DATA_DIR OUT` collects, `cmp REF OTHER...` compares.

GSM8K (exact final number), MMLU (single letter), and key-value retrieval at 16k/32k/56k
tokens. Greedy, thinking off; the same seeded subsets for every run so results pair up.
"""

import json
import math
import os
import random
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = os.environ.get("QE_BASE", "http://127.0.0.1:8012")
MODEL = "Qwen4-35B-A3B"
N_GSM, N_MMLU, N_NEEDLE = 400, 1000, 10
NEEDLE_LENGTHS = (16000, 32000, 56000)


def post(path, body, timeout=1800):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def chat(prompt, max_tokens):
    r = post("/v1/chat/completions", dict(
        model=MODEL, messages=[{"role": "user", "content": prompt}], max_tokens=max_tokens,
        temperature=0, chat_template_kwargs={"enable_thinking": False}))
    m = r["choices"][0]["message"]
    return (m.get("content") or "") + "\n" + (m.get("reasoning_content") or m.get("reasoning") or "")


def last_number(text):
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text.replace("$", ""))
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def gsm8k(data):
    rows = [json.loads(x) for x in open(f"{data}/gsm8k_test.jsonl")]
    rows = random.Random(0).sample(rows, N_GSM)
    items = []
    for r in rows:
        prompt = (f"{r['question']}\n\nSolve step by step. End with a line of the form "
                  "'Answer: <number>'.")
        items.append((prompt, r["answer"].split("####")[-1].strip().replace(",", "")))
    return items


def gsm_ok(text, gold):
    m = re.search(r"Answer:\s*\$?(-?[\d,]*\.?\d+)", text)
    got = m.group(1).replace(",", "") if m else last_number(text)
    try:
        return got is not None and abs(float(got) - float(gold)) < 1e-6
    except ValueError:
        return False


def mmlu(data):
    rows = [json.loads(x) for x in open(f"{data}/mmlu_test.jsonl")]
    rows = random.Random(0).sample(rows, N_MMLU)
    items = []
    for r in rows:
        opts = "\n".join(f"{'ABCD'[i]}. {c}" for i, c in enumerate(r["choices"]))
        prompt = (f"The following is a multiple choice question about {r['subject'].replace('_', ' ')}.\n\n"
                  f"{r['question']}\n{opts}\n\nAnswer with the letter only.")
        items.append((prompt, "ABCD"[r["answer"]]))
    return items


def mmlu_ok(text, gold):
    m = re.search(r"\b([ABCD])\b", text)
    return bool(m) and m.group(1) == gold


def needles():
    rnd = random.Random(3)
    words = "alpha bravo cedar delta ember fjord grove harbor iris jade kettle lumen".split()
    items = []
    for target in NEEDLE_LENGTHS:
        for i in range(N_NEEDLE):
            n_lines = int(target / 19.3)  # Qwen4 tokenizer: ~19.3 tokens per line
            kv = {}
            while len(kv) < n_lines:
                kv[f"{rnd.choice(words)}-{rnd.randint(1000, 9999)}"] = str(rnd.randint(10000, 99999))
            keys = list(kv)
            key = keys[int((i + 0.5) / N_NEEDLE * len(keys))]
            body = "\n".join(f"The value for key {k} is {v}." for k, v in kv.items())
            prompt = f"{body}\n\nQuestion: what is the value for key {key}?\nAnswer: The value for key {key} is"
            items.append((target, prompt, kv[key]))
    return items


def complete(prompt, max_tokens):
    return post("/v1/completions", dict(model=MODEL, prompt=prompt, max_tokens=max_tokens, temperature=0))["choices"][0]["text"]


def run(data, path):
    gs, mm, nd = gsm8k(data), mmlu(data), needles()
    with ThreadPoolExecutor(16) as ex:
        g = list(ex.map(lambda it: chat(it[0], 512), gs))
        m = list(ex.map(lambda it: chat(it[0], 8), mm))
    with ThreadPoolExecutor(4) as ex:
        n = list(ex.map(lambda it: complete(it[1], 8), nd))
    res = dict(
        gsm8k=[gsm_ok(t, gold) for t, (_, gold) in zip(g, gs)],
        mmlu=[mmlu_ok(t, gold) for t, (_, gold) in zip(m, mm)],
        needle={str(L): [gold in t for t, (l, _, gold) in zip(n, nd) if l == L] for L in NEEDLE_LENGTHS},
        raw=dict(gsm8k=g, mmlu=m, needle=n))
    json.dump(res, open(path, "w"))
    report(path, res)


def ci(k, n):
    p = k / n
    return 1.96 * math.sqrt(p * (1 - p) / n)


def report(name, r):
    g, m = r["gsm8k"], r["mmlu"]
    nd = " ".join(f"{int(L) // 1000}k {sum(v)}/{len(v)}" for L, v in r["needle"].items())
    print(f"{name}: gsm8k {sum(g) / len(g):.1%} ±{ci(sum(g), len(g)):.1%}  "
          f"mmlu {sum(m) / len(m):.1%} ±{ci(sum(m), len(m)):.1%}  needle {nd}")


def cmp(ref, others):
    A = json.load(open(ref))
    report(ref, A)
    for o in others:
        B = json.load(open(o))
        report(o, B)
        for task in ("gsm8k", "mmlu"):
            lost = sum(a and not b for a, b in zip(A[task], B[task]))
            won = sum(b and not a for a, b in zip(A[task], B[task]))
            print(f"    {task}: vs ref {won - lost:+d} ({won} fixed, {lost} broken of {len(A[task])})")


if __name__ == "__main__":
    run(sys.argv[2], sys.argv[3]) if sys.argv[1] == "run" else cmp(sys.argv[2], sys.argv[3:])
