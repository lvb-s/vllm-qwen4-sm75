#!/usr/bin/env python3
"""NVFP4 W4A16 linears on SM75: Marlin vs patches/nvfp4_gemv.py vs cuBLAS fp16.

Run inside the serving image (one GPU):
  python3 bench/nvfp4_gemv_microbench.py [--sweep] [--tp 4] [--ms 1,2,4,8,16]
Each op is captured CALLS times in one CUDA graph, rotating over enough weight
copies (>= 24 MB) that L2 is cold, as in a real decode step.
"""

import argparse
import itertools
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "patches"))
import nvfp4_gemv as G  # noqa: E402
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (  # noqa: E402
    apply_fp4_marlin_linear,
    prepare_fp4_layer_for_marlin,
)

E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])
CALLS = 64


def shapes(tp: int):
    return {
        "gdn_in_proj": ((8192 + 4096) // tp, 2048),
        "gdn_out_proj": (2048, 4096 // tp),
        "qsa_qkv": ((8192 + 512 + 512) // tp, 2048),
        "o_proj": (2048, 4096 // tp),
        "shexp_gate_up": (1024 // tp, 2048),
        "shexp_down": (2048, 512 // tp),
    }


def make_weight(n, k, dev):
    w = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=dev)
    s = (torch.rand(n, k // 16, device=dev) * 440 + 1).to(torch.float8_e4m3fn)
    g = torch.tensor(2e-4, device=dev)
    return w, s, g


def dequant(w, s, g):
    lut = E2M1.to(w.device)
    codes = torch.stack([w & 0xF, w >> 4], dim=-1).reshape(w.shape[0], -1).long()
    return lut[codes] * s.float().repeat_interleave(16, dim=1) * g


def marlin_layer(w, s, g):
    layer = torch.nn.Module()
    n, k = w.shape[0], w.shape[1] * 2
    layer.weight = torch.nn.Parameter(w.clone(), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(s.clone(), requires_grad=False)
    layer.weight_global_scale = torch.nn.Parameter(g.clone(), requires_grad=False)
    layer.output_size_per_partition, layer.input_size_per_partition = n, k
    layer.params_dtype = torch.float16
    layer.bias = None
    prepare_fp4_layer_for_marlin(layer)
    return layer


def graph_us(fns) -> float:
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for f in fns[:4]:
            f()
    torch.cuda.current_stream().wait_stream(s)
    calls = CALLS if len(fns) < CALLS else len(fns)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(calls):
            fns[i % len(fns)]()
    g.replay()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(5):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        torch.cuda.synchronize()
        best = min(best, a.elapsed_time(b) * 1000 / calls)
    return best


def copies_for(nbytes):
    return max(2, -(-24 * 2**20 // nbytes))


def err(out, ref):
    e = (out.float() - ref).abs()
    return e.max().item(), (e / ref.abs().clamp_min(ref.abs().mean())).max().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--ms", default="1,2,4,8,16")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    dev = torch.device("cuda")
    ms = [int(v) for v in args.ms.split(",")]
    torch.manual_seed(0)
    G._load()

    print(f"device={torch.cuda.get_device_name()} tp={args.tp}")
    print("shape            N     K     M marlin_us ours_us cublas_us ours_GB/s marlin_GB/s "
          "ours_abs ours_rel marlin_rel cfg")
    for name, (n, k) in shapes(args.tp).items():
        if args.only and name not in args.only.split(","):
            continue
        q_bytes = n * k // 2 + n * k // 16
        nc = copies_for(q_bytes)
        ws = [make_weight(n, k, dev) for _ in range(nc)]
        mls = [marlin_layer(*w) for w in ws]
        packed = [G.repack(w[0], w[1]) for w in ws]
        ops = [G.Nvfp4Sm75Linear(n, k, w[2]) for w in ws]
        fp16_nc = copies_for(n * k * 2)
        dense = [dequant(*ws[i % nc]).half() for i in range(fp16_nc)]

        cfg = ops[0].warps, ops[0].unroll
        if args.sweep:
            res = []
            for warps, unroll in itertools.product((2, 4, 8, 16), (1, 2, 4)):
                if warps * unroll > k // 64 * 2:
                    continue
                tot = 0.0
                for m in (1, 4, 16):
                    x = torch.randn(m, k, device=dev, dtype=torch.float16)
                    tot += graph_us([lambda i=i: torch.ops.sm75_nvfp4.gemv(
                        x, packed[i][0], packed[i][1], ops[i].global_scale, None, n, warps, unroll)
                        for i in range(nc)])
                res.append((tot, (warps, unroll)))
            res.sort()
            print(f"  sweep {name}: " + " ".join(f"{c}={t / 3:.1f}" for t, c in res[:4]))
            cfg = res[0][1]
            for op in ops:
                op.warps, op.unroll = cfg

        for m in ms:
            x = torch.randn(m, k, device=dev, dtype=torch.float16)
            ref = x.float() @ dequant(*ws[0]).T
            o_abs, o_rel = err(ops[0](x, *packed[0]), ref)
            _, m_rel = err(apply_fp4_marlin_linear(x, mls[0].weight, mls[0].weight_scale,
                                                   mls[0].weight_global_scale, None, n, k), ref)
            t_m = graph_us([lambda i=i: apply_fp4_marlin_linear(
                x, mls[i].weight, mls[i].weight_scale, mls[i].weight_global_scale, None, n, k)
                for i in range(nc)])
            t_o = graph_us([lambda i=i: ops[i](x, *packed[i]) for i in range(nc)])
            t_c = graph_us([lambda i=i: torch.nn.functional.linear(x, dense[i])
                            for i in range(fp16_nc)])
            extra = ""
            if m > 16:
                _, c_rel = err(torch.nn.functional.linear(x, dense[0]), ref)
                t_g = graph_us([lambda i=i: torch.ops.sm75_nvfp4.gemv(
                    x, *packed[i], ops[i].global_scale, None, n, *cfg) for i in range(nc)])
                t_d = graph_us([lambda i=i: torch.ops.sm75_nvfp4.linear(
                    x, *packed[i], ops[i].global_scale, None, n, *cfg, 0) for i in range(nc)])
                extra = f" mma={t_g:.1f} deq+cublas={t_d:.1f} cublas_rel={c_rel:.1e}"
            print(f"{name:14s} {n:5d} {k:5d} {m:5d} {t_m:9.1f} {t_o:7.1f} {t_c:9.1f} "
                  f"{q_bytes / t_o / 1e3:9.0f} {q_bytes / t_m / 1e3:11.0f} "
                  f"{o_abs:8.1e} {o_rel:8.1e} {m_rel:10.1e} {cfg}{extra}")


if __name__ == "__main__":
    main()
