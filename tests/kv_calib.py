#!/usr/bin/env python3
"""Capture real QSA K/V for the NVFP4 KV cache: block-amax statistics and a dump.

Runs the model in-process on one GPU (weights partly CPU-offloaded), hooks the QSA
cache write and attention, and
  1. prints per-layer |K|/|V| block-amax quantiles over GSM8K + MMLU prompts,
  2. saves K/V of every token and Q of the last rows of one 16k-token needle prompt
     (the --kv-dump input of test_nvfp4_kv.py).

    python3 kv_calib.py /models/Qwen4-35B-A3B-NVFP4 /evaldata /work/kv_dump.pt
"""

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import torch  # noqa: E402

from quality_eval import gsm8k, mmlu, needles  # noqa: E402

Q_ROWS = 256
# Used when no eval data dir is given ("-").
PROMPTS = [
    "A train leaves at 9:40 and travels 210 km at 84 km/h. When does it arrive? Solve step by step.",
    "Natalia sold clips to 48 friends in April and half as many in May. How many in total? Step by step.",
    "A shop sells pens at 3 for $2. How much do 27 pens cost? Explain.",
    "If 5 machines make 5 widgets in 5 minutes, how long do 100 machines take for 100 widgets?",
    "Compute the sum of the first 50 odd numbers and explain the pattern.",
    "Which gas makes up most of Earth's atmosphere?\nA. Oxygen\nB. Nitrogen\nC. Argon\nD. CO2\nAnswer with the letter.",
    "Explain the difference between mitosis and meiosis in a short paragraph.",
    "What caused the fall of the Western Roman Empire? Give three factors.",
    "Summarize the plot of Hamlet in five sentences.",
    "Explain how public-key cryptography works to a high-school student.",
    "Write a Python function that returns the longest palindromic substring, with comments.",
    "Write a SQL query for the top 3 customers by total order value in 2023.",
    "Explain what a hash map is and its average time complexity for lookups.",
    "Translate to English: 'Сегодня утром мы обсуждали план релиза и решили перенести демо на пятницу.'",
    "Напиши короткое письмо коллеге с просьбой перенести встречу на завтра.",
    "Объясни, как работает трансформер в машинном обучении, простыми словами.",
    "Describe the water cycle, including evaporation, condensation and precipitation.",
    "What is the derivative of x^3 * sin(x)? Show the steps.",
    "A rectangle has perimeter 36 and area 80. Find its sides.",
    "List five practical tips for improving sleep quality, with one sentence each.",
    "Explain the causes of inflation and how central banks respond.",
    "Write a haiku about autumn rain, then explain its imagery.",
    "What is the capital of Australia, and why was it chosen?",
    "Explain the Monty Hall problem and why switching is better.",
    "Give a JSON object describing a book with title, author, year and tags.",
    "Describe how TCP establishes a connection.",
    "Prove that the square root of 2 is irrational.",
    "Compare Rust and Go for writing network services.",
    "What are the main differences between DNA and RNA?",
    "Explain gradient descent and the role of the learning rate.",
    "Write a short story opening set on a space station, about 100 words.",
    "How does a refrigerator move heat from inside to outside?",
]
BINS = torch.arange(-24, 13)  # log2 of block amax


class Recorder:
    def __init__(self):
        self.capture = False
        self.reset()

    def reset(self):
        self.hist = {}
        self.amax = {}
        self.kv = {}
        self.q = {}

    def kv_update(self, layer, key, value):
        name = layer.layer_name
        n = key.shape[0]
        for side, x in (("k", key), ("v", value)):
            blocks = x.float().unflatten(-1, (-1, 16)).abs().amax(-1).flatten()
            exp = torch.log2(blocks.clamp(min=2.0**-30)).floor().clamp(-24, 12)
            h = torch.bincount((exp + 24).long(), minlength=len(BINS)).cpu()
            self.hist[(name, side)] = self.hist.get((name, side), 0) + h
            self.amax[(name, side)] = max(self.amax.get((name, side), 0.0), blocks.max().item())
        if self.capture:
            self.kv.setdefault(name, []).append((key[:n].half().cpu(), value[:n].half().cpu()))

    def query(self, layer, query, num_tokens):
        if self.capture:
            self.q.setdefault(layer.layer_name, []).append(query[:num_tokens].half().cpu())


REC = Recorder()


def install_hooks():
    from vllm.models.qwen4_exp.nvidia import model  # noqa: F401  (qsa imports it)
    from vllm.models.qwen4_exp.nvidia import qsa

    impl = qsa.Qwen4ExpQSAImpl
    orig_update, orig_forward = impl.do_kv_cache_update, impl.forward

    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        REC.kv_update(layer, key, value)
        return orig_update(self, layer, key, value, kv_cache, slot_mapping)

    def forward(self, layer, query, kv_cache, attn_metadata, output, **kw):
        REC.query(layer, query, attn_metadata.num_actual_tokens)
        return orig_forward(self, layer, query, kv_cache, attn_metadata, output, **kw)

    impl.do_kv_cache_update = do_kv_cache_update
    impl.forward = forward


def report():
    print("layer side amax | block-amax quantiles (log2): 0.01% 1% 50% 99% max | "
          "frac blocks amax<6*2^-6 (E4M3 subnormal scale at global 1)")
    for (name, side), h in sorted(REC.hist.items()):
        c = h.cumsum(0).double() / h.sum()
        q = [int(BINS[(c >= p).nonzero()[0]]) for p in (1e-4, 1e-2, 0.5, 0.99)]
        small = h[BINS < -4].sum().item() / h.sum().item()  # amax < 2^-4 ~ 6 * 2^-6 = 0.094
        print(f"{name} {side} {REC.amax[(name, side)]:.3g} | {q} max {int(BINS[h.nonzero().max()])}"
              f" | {small:.2e}")


def main():
    from vllm import LLM, SamplingParams
    from vllm_sm75_qwen4 import prepare_config

    checkpoint, data, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    install_hooks()
    with TemporaryDirectory(prefix="qwen4-sm75-") as directory:
        model = Path(directory)
        for path in checkpoint.iterdir():
            if path.name != "config.json":
                (model / path.name).symlink_to(path)
        import json

        (model / "config.json").write_text(json.dumps(prepare_config(checkpoint, False)))
        llm = LLM(
            model=str(model), tokenizer=str(checkpoint), dtype="half",
            quantization="modelopt_mixed", moe_backend="marlin", kv_cache_dtype="auto",
            max_model_len=20000, max_num_seqs=16, max_num_batched_tokens=4096,
            gpu_memory_utilization=0.93, cpu_offload_gb=float(os.environ.get("OFFLOAD_GB", 9)),
            enforce_eager=True, enable_prefix_caching=False,
            engram_config={"cpu_offload": True, "disk_offload": False},
            additional_config={"gdn_prefill_backend": "flashqla_legacy"},
            limit_mm_per_prompt={"image": 0, "video": 0},
        )
        REC.reset()
        if data != "-":
            prompts = [p for p, _ in gsm8k(data)[:48]] + [p for p, _ in mmlu(data)[:48]]
        else:
            prompts = PROMPTS
        texts = llm.chat([[{"role": "user", "content": p}] for p in prompts],
                         SamplingParams(max_tokens=160, temperature=0),
                         chat_template_kwargs={"enable_thinking": False})
        print("sample:", texts[0].outputs[0].text[:200].replace("\n", " "))
        report()
        stats = (dict(REC.hist), dict(REC.amax))

        target, prompt, gold = next(n for n in needles() if n[0] == 16000)
        REC.reset()
        REC.capture = True
        res = llm.generate([prompt], SamplingParams(max_tokens=8, temperature=0))
        print("needle:", repr(res[0].outputs[0].text), "gold", gold)
        REC.capture = False
        dump = {"hist": stats[0], "amax": stats[1], "layers": {}}
        for name, chunks in REC.kv.items():
            k = torch.cat([c[0] for c in chunks])
            v = torch.cat([c[1] for c in chunks])
            q = torch.cat(REC.q[name])
            # Prefill rows are the prompt; keep the queries of its last Q_ROWS tokens.
            n_prompt = len(res[0].prompt_token_ids)
            dump["layers"][name] = {"k": k[:n_prompt], "v": v[:n_prompt],
                                    "q": q[n_prompt - Q_ROWS:n_prompt]}
        torch.save(dump, out)
        print("saved", out, {n: tuple(d["k"].shape) for n, d in dump["layers"].items()})


if __name__ == "__main__":
    main()
