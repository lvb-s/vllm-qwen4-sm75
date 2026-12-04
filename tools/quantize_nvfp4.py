#!/usr/bin/env python3
"""Qwen4-35B-A3B bf16 -> ModelOpt MIXED_PRECISION checkpoint for weight-only Turing kernels.

Layout follows nvidia/Qwen3.8-Flash-Next-NVFP4, which the SM75 fork already loads:

- routed experts of the 40 decoder layers: NVFP4 (E2M1 values, FP8 E4M3 scale per 16
  weights, fp32 scale per projection; gate and up of one expert share that scale);
- MTP routed experts: FP8 E4M3 with a bf16 scale per 128x128 block (FP8_PB_WO);
- the n-gram embedding table: FP8 E4M3 with one bf16 scale for all 128 shards;
- everything else: copied as bf16.

Weights are quantized round-to-nearest, as ModelOpt does for weights. `input_scale` is
written as 1.0: the checkpoint targets W4A16 kernels (Marlin, Humming), which never
quantize activations. Do not serve it with NVFP4 activations (W4A4 on Blackwell).
"""

import argparse
import json
import os
import re
import shutil
import time
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import torch
from safetensors import safe_open
from safetensors.torch import save_file

E2M1_MAX = 6.0
E4M3_MAX = 448.0
NVFP4_GROUP = 16
FP8_BLOCK = 128

EXPERTS = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$")
MTP_EXPERTS = re.compile(r"^mtp\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$")
NGRAM = re.compile(r"^(model\.language_model\.layers\.\d+\.ple\.ple_embedding\.ngram_embedding)\.shard_\d+\.weight$")

# E2M1 magnitudes indexed by code; midpoints decide rounding (ties go to the even code).
_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
_E2M1_MID = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])


def _e2m1_codes(x: torch.Tensor) -> torch.Tensor:
    mag = x.abs()
    code = torch.bucketize(mag, _E2M1_MID, right=False)
    # bucketize puts exact midpoints into the lower bucket; move odd lower codes up (ties to even)
    tie = (code < 7) & (mag == _E2M1_MID[code.clamp(max=6)]) & (code % 2 == 1)
    code = code + tie.to(code.dtype)
    sign = (x < 0) & (code > 0)
    return (code | (sign.to(code.dtype) << 3)).to(torch.uint8)


def nvfp4(w: torch.Tensor, global_amax: torch.Tensor):
    """w: [out, in] fp32. Returns packed uint8 [out, in/2], fp8 [out, in/16], fp32 scalar."""
    out_f, in_f = w.shape
    scale_2 = (global_amax / (E2M1_MAX * E4M3_MAX)).clamp(min=torch.finfo(torch.float32).tiny)
    g = w.view(out_f, in_f // NVFP4_GROUP, NVFP4_GROUP)
    block_amax = g.abs().amax(-1)
    scale = (block_amax / (E2M1_MAX * scale_2)).clamp(max=E4M3_MAX).to(torch.float8_e4m3fn)
    denom = scale.to(torch.float32) * scale_2
    q = torch.where(denom[..., None] > 0, g / denom[..., None], torch.zeros_like(g))
    codes = _e2m1_codes(q.clamp(-E2M1_MAX, E2M1_MAX)).view(out_f, in_f)
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    return packed.contiguous(), scale.contiguous(), scale_2.reshape(()).to(torch.float32)


def fp8_block(w: torch.Tensor):
    """w: [out, in] fp32 -> fp8 [out, in], bf16 scale_inv [ceil(out/128), ceil(in/128)]."""
    out_f, in_f = w.shape
    po, pi = -out_f % FP8_BLOCK, -in_f % FP8_BLOCK
    wp = torch.nn.functional.pad(w, (0, pi, 0, po))
    b = wp.view((out_f + po) // FP8_BLOCK, FP8_BLOCK, (in_f + pi) // FP8_BLOCK, FP8_BLOCK)
    amax = b.abs().amax(dim=(1, 3))
    scale_inv = (amax / E4M3_MAX).clamp(min=1e-12).to(torch.bfloat16)
    s = scale_inv.to(torch.float32)[:, None, :, None]
    q = (b / s).clamp(-E4M3_MAX, E4M3_MAX).view(out_f + po, in_f + pi)[:out_f, :in_f]
    return q.to(torch.float8_e4m3fn).contiguous(), scale_inv.contiguous()


def quantize_experts(prefix, kind, t, out):
    if kind == "gate_up_proj":
        inter = t.shape[1] // 2
        for e in range(t.shape[0]):
            w = t[e].to(torch.float32)
            gate, up = w[:inter], w[inter:]
            amax = w.abs().amax()
            for name, part in (("gate_proj", gate), ("up_proj", up)):
                p, s, s2 = nvfp4(part, amax)
                k = f"{prefix}.{e}.{name}"
                out[f"{k}.weight"], out[f"{k}.weight_scale"] = p, s
                out[f"{k}.weight_scale_2"], out[f"{k}.input_scale"] = s2, torch.ones(())
    else:
        for e in range(t.shape[0]):
            w = t[e].to(torch.float32)
            p, s, s2 = nvfp4(w, w.abs().amax())
            k = f"{prefix}.{e}.down_proj"
            out[f"{k}.weight"], out[f"{k}.weight_scale"] = p, s
            out[f"{k}.weight_scale_2"], out[f"{k}.input_scale"] = s2, torch.ones(())


def fp8_experts(prefix, kind, t, out):
    if kind == "gate_up_proj":
        inter = t.shape[1] // 2
        for e in range(t.shape[0]):
            w = t[e].to(torch.float32)
            for name, part in (("gate_proj", w[:inter]), ("up_proj", w[inter:])):
                q, s = fp8_block(part)
                out[f"{prefix}.{e}.{name}.weight"], out[f"{prefix}.{e}.{name}.weight_scale_inv"] = q, s
    else:
        for e in range(t.shape[0]):
            q, s = fp8_block(t[e].to(torch.float32))
            out[f"{prefix}.{e}.down_proj.weight"], out[f"{prefix}.{e}.down_proj.weight_scale_inv"] = q, s


def ngram_amax(src, wmap):
    amax = {}
    for k, f in wmap.items():
        m = NGRAM.match(k)
        if not m:
            continue
        with safe_open(os.path.join(src, f), "pt") as fh:
            a = fh.get_tensor(k).abs().amax().float()
        amax[m.group(1)] = torch.maximum(amax.get(m.group(1), a), a)
    return amax


def done_shard(path):
    try:
        with safe_open(path, "pt") as fh:
            keys = list(fh.keys())
            return keys, sum(_nbytes(fh, k) for k in keys)
    except Exception:
        return None


def _nbytes(fh, k):
    s = fh.get_slice(k)
    n = 1
    for d in s.get_shape():
        n *= d
    return n * _DTYPE_BYTES[s.get_dtype()]


_DTYPE_BYTES = {"F32": 4, "BF16": 2, "F16": 2, "U8": 1, "F8_E4M3": 1, "I64": 8, "I32": 4}


def convert_shard(src, dst, fname, keys, ngram_scale, threads):
    path = os.path.join(dst, fname)
    if os.path.exists(path) and (prev := done_shard(path)):
        return {k: fname for k in prev[0]}, prev[1]
    torch.set_num_threads(threads)
    out = {}
    with safe_open(os.path.join(src, fname), "pt") as fh:
        for k in keys:
            t = fh.get_tensor(k)
            if m := EXPERTS.match(k):
                quantize_experts(f"model.language_model.layers.{m.group(1)}.mlp.experts", m.group(2), t, out)
            elif m := MTP_EXPERTS.match(k):
                fp8_experts(f"mtp.layers.{m.group(1)}.mlp.experts", m.group(2), t, out)
            elif m := NGRAM.match(k):
                s = ngram_scale[m.group(1)].to(torch.float32)
                out[k] = (t.to(torch.float32) / s).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
            else:
                out[k] = t.contiguous()
    save_file(out, os.path.join(dst, fname), metadata={"format": "pt"})
    return {k: fname for k in out}, sum(v.numel() * v.element_size() for v in out.values())


def quant_config(text_cfg):
    layers = {f"model.language_model.layers.{i}.mlp.experts": {"quant_algo": "NVFP4", "group_size": NVFP4_GROUP}
              for i in range(text_cfg["num_hidden_layers"])}
    for i in text_cfg.get("ple_layer_ids", []):  # 1-based layer numbers
        layers[f"model.language_model.layers.{i - 1}.ple.ple_embedding.ngram_embedding"] = {"quant_algo": "FP8"}
    for i in range(text_cfg.get("mtp_num_hidden_layers", 0)):
        layers[f"mtp.layers.{i}.mlp.experts"] = {"quant_algo": "FP8_PB_WO", "group_size": FP8_BLOCK}
    return {
        "quant_method": "modelopt",
        "quant_algo": "MIXED_PRECISION",
        "kv_cache_quant_algo": None,
        "producer": {"name": "vllm-qwen4-sm75/tools/quantize_nvfp4.py", "version": "1"},
        "quantized_layers": layers,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(args.dst, exist_ok=True)

    wmap = json.load(open(os.path.join(args.src, "model.safetensors.index.json")))["weight_map"]
    t0 = time.time()
    amax = ngram_amax(args.src, wmap)
    scales = {k: (a / E4M3_MAX).to(torch.bfloat16) for k, a in amax.items()}
    print(f"ngram amax pass {time.time() - t0:.0f}s: { {k: float(v) for k, v in scales.items()} }", flush=True)

    by_file = {}
    for k, f in wmap.items():
        by_file.setdefault(f, []).append(k)

    threads = max(1, os.cpu_count() // args.workers)
    new_map, total = {}, 0
    # One process per shard: freed tensors otherwise stay in malloc arenas and RSS keeps growing.
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(args.workers, mp_context=ctx, max_tasks_per_child=1) as pool:
        futs = {pool.submit(convert_shard, args.src, args.dst, f, ks, scales, threads): f for f, ks in sorted(by_file.items())}
        for fut in futs:
            try:
                m, n = fut.result()
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)
                raise
            new_map.update(m)
            total += n
            print(f"{futs[fut]} done, {time.time() - t0:.0f}s", flush=True)

    extra = {}
    for prefix, s in scales.items():
        extra[f"{prefix}.weight_scale"] = s.reshape(1)
    save_file(extra, os.path.join(args.dst, "model-ngram-scale.safetensors"), metadata={"format": "pt"})
    new_map.update({k: "model-ngram-scale.safetensors" for k in extra})

    json.dump({"metadata": {"total_size": total + 2 * len(extra)}, "weight_map": dict(sorted(new_map.items()))},
              open(os.path.join(args.dst, "model.safetensors.index.json"), "w"), indent=2)

    cfg = json.load(open(os.path.join(args.src, "config.json")))
    qc = quant_config(cfg["text_config"])
    cfg["quantization_config"] = qc
    json.dump(cfg, open(os.path.join(args.dst, "config.json"), "w"), indent=2)
    hf = {k: v for k, v in qc.items() if k != "quant_method"}
    hf["group_size"] = NVFP4_GROUP
    json.dump(hf, open(os.path.join(args.dst, "hf_quant_config.json"), "w"), indent=2)

    serving_layout(args.src, args.dst)
    print(f"done in {time.time() - t0:.0f}s, {total / 1e9:.1f} GB", flush=True)


NATIVE_FILES = ("tokenizer_config.json", "tokenization_qwen4.py", "encoding_qwen4.py", "processing_qwen4.py",
                "qwen4_detector.py", "tiktoken.model", "preprocessor_config.json", "processor_config.json",
                "video_preprocessor_config.json")


def serving_layout(src, dst):
    """Root gets the HF tokenizer and Jinja template from tokenizer-compat/ and Qwen3VLProcessor configs
    (same image parameters), so vLLM needs no remote code. Qwen4's own files move to qwen4-native/."""
    skip = {"model.safetensors.index.json", "config.json", ".gitattributes", "configuration.json"}
    for f in os.listdir(src):
        p = os.path.join(src, f)
        if os.path.isfile(p) and not f.endswith(".safetensors") and f not in skip and f not in NATIVE_FILES:
            shutil.copy2(p, os.path.join(dst, f))
    native = os.path.join(dst, "qwen4-native")
    os.makedirs(native, exist_ok=True)
    for f in NATIVE_FILES:
        if os.path.exists(os.path.join(src, f)):
            shutil.copy2(os.path.join(src, f), os.path.join(native, f))
    compat = os.path.join(src, "tokenizer-compat")
    for f in os.listdir(compat):
        shutil.copy2(os.path.join(compat, f), os.path.join(dst, f))
    for f in ("preprocessor_config.json", "video_preprocessor_config.json"):
        cfg = json.load(open(os.path.join(src, f)))
        cfg.pop("auto_map", None)
        cfg["processor_class"] = "Qwen3VLProcessor"
        json.dump(cfg, open(os.path.join(dst, f), "w"), indent=4)
    json.dump({"processor_class": "Qwen3VLProcessor"}, open(os.path.join(dst, "processor_config.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
