#!/usr/bin/env python3
"""Add NVFP4 dense projections to a checkpoint made by quantize_nvfp4.py.

Decode on Turing reads the bf16 dense projections through cuBLAS gemv every token;
with the experts already NVFP4 they are half of the decode step. This rewrites the
GDN in/out projections, the QSA q/k/v/o projections and the shared experts of the 40
decoder layers to NVFP4 (served as W4A16 through Marlin). Projections that vLLM fuses
into one linear (q/k/v, in_proj_qkv/in_proj_z, gate/up) share one global scale.
The MTP layer, router, embeddings, lm_head and hyper-connection weights stay bf16.
Shards without such tensors are hardlinked.
"""

import argparse
import json
import os
import re
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from quantize_nvfp4 import NVFP4_GROUP, nvfp4

LAYER = r"^model\.language_model\.layers\.(\d+)\."
DENSE = re.compile(LAYER + r"(linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj)"
                   r"|self_attn\.(?:q_proj|k_proj|v_proj|o_proj)"
                   r"|mlp\.shared_expert\.(?:gate_proj|up_proj|down_proj))\.weight$")
FUSED = {"in_proj_qkv": "in_proj_qkvz", "in_proj_z": "in_proj_qkvz",
         "q_proj": "qkv_proj", "k_proj": "qkv_proj", "v_proj": "qkv_proj",
         "gate_proj": "gate_up_proj", "up_proj": "gate_up_proj"}


def group_of(key):
    """Global-scale group: the vLLM linear the projection is loaded into."""
    m = DENSE.match(key)
    module = m.group(2)
    parent, name = module.rsplit(".", 1)
    return f"{m.group(1)}.{parent}.{FUSED.get(name, name)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="checkpoint written by quantize_nvfp4.py")
    ap.add_argument("--dst", required=True)
    args = ap.parse_args()
    os.makedirs(args.dst, exist_ok=True)

    index = json.load(open(os.path.join(args.src, "model.safetensors.index.json")))
    wmap = index["weight_map"]
    dense = {k: f for k, f in wmap.items() if DENSE.match(k)}

    amax = {}
    for k, f in dense.items():
        with safe_open(os.path.join(args.src, f), "pt") as fh:
            a = fh.get_tensor(k).abs().amax().float()
        g = group_of(k)
        amax[g] = torch.maximum(amax.get(g, a), a)

    new_map, total = {}, 0
    for fname in sorted(set(wmap.values())):
        keys = [k for k, f in wmap.items() if f == fname]
        src, dst = os.path.join(args.src, fname), os.path.join(args.dst, fname)
        if not any(k in dense for k in keys):
            if not os.path.exists(dst):
                os.link(src, dst)
            new_map.update({k: fname for k in keys})
            total += os.path.getsize(src)
            continue
        out = {}
        with safe_open(src, "pt") as fh:
            for k in keys:
                t = fh.get_tensor(k)
                if k in dense:
                    p, s, s2 = nvfp4(t.to(torch.float32), amax[group_of(k)])
                    base = k[: -len(".weight")]
                    out[k], out[f"{base}.weight_scale"] = p, s
                    out[f"{base}.weight_scale_2"], out[f"{base}.input_scale"] = s2, torch.ones(())
                else:
                    out[k] = t.contiguous()
        save_file(out, dst, metadata={"format": "pt"})
        new_map.update({k: fname for k in out})
        total += sum(v.numel() * v.element_size() for v in out.values())
        print(f"{fname} rewritten", flush=True)

    json.dump({"metadata": {"total_size": total}, "weight_map": dict(sorted(new_map.items()))},
              open(os.path.join(args.dst, "model.safetensors.index.json"), "w"), indent=2)

    layers = {k[: -len(".weight")]: {"quant_algo": "NVFP4", "group_size": NVFP4_GROUP} for k in dense}
    cfg = json.load(open(os.path.join(args.src, "config.json")))
    cfg["quantization_config"]["quantized_layers"].update(layers)
    json.dump(cfg, open(os.path.join(args.dst, "config.json"), "w"), indent=2)
    hf = json.load(open(os.path.join(args.src, "hf_quant_config.json")))
    hf["quantized_layers"].update(layers)
    json.dump(hf, open(os.path.join(args.dst, "hf_quant_config.json"), "w"), indent=2)

    skip = {"model.safetensors.index.json", "config.json", "hf_quant_config.json", "artifact_manifest.json"}
    for f in os.listdir(args.src):
        p = os.path.join(args.src, f)
        if f in skip or f.endswith(".safetensors"):
            continue
        if os.path.isdir(p):
            shutil.copytree(p, os.path.join(args.dst, f), dirs_exist_ok=True)
        else:
            shutil.copy2(p, os.path.join(args.dst, f))
    print(f"{len(dense)} dense projections -> NVFP4, {total / 1e9:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
