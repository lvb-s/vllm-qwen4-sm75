#!/usr/bin/env python3
"""NVFP4 QSA K/V cache: store kernel + sparse paged attention vs an fp16 reference.

Runs inside the r5 image on one SM75 GPU:
    python3 test_nvfp4_kv.py [--kv-dump kv_dump.pt] [--bench]

Every case writes K/V through the NVFP4 store kernel (checked byte-for-byte against
a torch quantizer) and runs the NVFP4 sparse attention kernel; the fp8 column runs the
stock QSA kernel on an fp8 (per-tensor, scale 1) cache of the same data, the format
NVFP4 replaces. Errors are against fp32 attention over the unquantized fp16 K/V:
relative max / mean abs error (normalized by mean |ref|) and min / mean cosine over
(row, head). --kv-dump (from kv_calib.py) adds per-layer cases with the model's real
K/V and the queries of the last prompt tokens, each attending its top-2048 keys by
true score (as the QSA indexer selects).
"""

import argparse

import torch
import torch.nn.functional as F

from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention
from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4_kv import (
    nvfp4_kv_cell_bytes,
    qsa_nvfp4_kv_store,
    qsa_nvfp4_sparse_paged_attention,
)

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
TOPK = 2048


def ref_quantize(x: torch.Tensor, global_scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """[T, H, D] -> codes [T, H, D/2] uint8, scales [T, H, D/16] (E4M3 bits)."""
    blocks = (x.float() / global_scale).unflatten(-1, (-1, 16))
    scale = (blocks.abs().amax(-1) / 6).clamp(max=448).to(torch.float8_e4m3fn)
    dec = scale.float()
    y = blocks / torch.where(dec > 0, dec, torch.inf).unsqueeze(-1)
    a = y.abs()
    code = sum(c.int() for c in (a > 0.25, a >= 0.75, a > 1.25, a >= 1.75, a > 2.5, a >= 3.5, a > 5))
    code = torch.where(y < 0, code | 8, code).flatten(-2)
    packed = (code[..., 0::2] | (code[..., 1::2] << 4)).to(torch.uint8)
    return packed, scale.view(torch.uint8)


def ref_dequantize(packed: torch.Tensor, scales: torch.Tensor, global_scale: float):
    code = torch.stack((packed & 0xF, packed >> 4), -1).flatten(-2).long()
    val = E2M1.to(packed.device)[code & 7] * torch.where(code >= 8, -1.0, 1.0)
    scale = scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, -1)
    return val * scale * global_scale


def synthetic(kind, context, rows, group, gen):
    k = torch.randn(context, 1, 256, generator=gen)
    v = torch.randn(context, 1, 256, generator=gen)
    if kind == "outlier":
        # A few large K channels; heavy-tailed V with per-token magnitude 2^-6..2^3.
        k[..., torch.randperm(256, generator=gen)[:8]] *= 12
        v = torch.distributions.StudentT(3.0).sample((context, 1, 256)).clamp(-50, 50)
        v *= torch.exp2(torch.empty(context, 1, 1).uniform_(-6, 3, generator=gen))
    q = torch.randn(rows, group, 256, generator=gen)
    return k.half(), v.half(), q.half()


def select(q, k, rows_end, by_score, gen):
    """[rows, TOPK + 1] sorted selections (+ count column) of each row's prefix."""
    sel = torch.full((len(rows_end), TOPK + 1), -1, dtype=torch.int32)
    for r, end in enumerate(rows_end):
        n = min(TOPK, end)
        if by_score:
            s = (q[r].float().cuda() @ k[:end, 0].float().cuda().T).amax(0)
            idx = s.topk(n).indices.cpu()
        else:
            idx = torch.randperm(end, generator=gen)[:n]
        sel[r, :n] = idx.sort().values.int()
        sel[r, TOPK] = n
    return sel.cuda()


def run_case(name, k, v, q, sel, page, use_prefill, args, gen, k_global=1.0, v_global=1.0):
    context, heads, dim = k.shape
    rows, nq, _ = q.shape
    k, v, q = k.cuda(), v.cuda(), q.cuda()
    pages = (context + page - 1) // page
    block_table = (torch.randperm(pages + 3, generator=gen)[:pages]).int().cuda()[None]
    pos = torch.arange(context, device="cuda")
    slots = block_table[0].long()[pos // page] * page + pos % page
    pad = torch.full((5,), -1, dtype=torch.long, device="cuda")

    cell = nvfp4_kv_cell_bytes(dim)
    cache = torch.zeros(pages + 3, page, heads, 2 * cell, dtype=torch.uint8, device="cuda")
    qsa_nvfp4_kv_store(torch.cat((k, k[:5])), torch.cat((v, v[:5])), cache,
                       torch.cat((slots, pad)), k_global, v_global)
    kp, ks = ref_quantize(k, k_global)
    vp, vs = ref_quantize(v, v_global)
    stored = cache.view(-1, heads, 2 * cell)[slots]
    byte_match = (stored == torch.cat((kp, ks, vp, vs), -1)).float().mean().item()
    kq, vq = ref_dequantize(kp, ks, k_global), ref_dequantize(vp, vs, v_global)

    fp8 = torch.zeros(pages + 3, page, heads, 2 * dim, dtype=torch.uint8, device="cuda")
    fp8.view(-1, heads, 2 * dim)[slots] = torch.cat((k, v), -1).to(torch.float8_e4m3fn).view(torch.uint8)
    k8, v8 = fp8.split(dim, -1)

    gate = torch.randn(rows, nq * dim, generator=gen).cuda().half()
    token_to_req = torch.zeros(rows, dtype=torch.int32, device="cuda")

    def reference(kk, vv):
        out = torch.empty(rows, nq, dim, device="cuda")
        for r in range(rows):
            idx = sel[r, : int(sel[r, TOPK])].long()
            s = q[r].float() @ kk[idx, 0].float().T * dim**-0.5
            out[r] = torch.softmax(s, -1) @ vv[idx, 0].float()
        return out * torch.sigmoid(gate.view_as(out).float())

    def nvfp4():
        return qsa_nvfp4_sparse_paged_attention(
            q, cache, sel, block_table, token_to_req, use_prefill, torch.empty_like(q),
            k_global, v_global, gate)

    def fp8_kernel():
        return qsa_sparse_paged_attention(
            q, k8, v8, sel, block_table, token_to_req, use_prefill, torch.empty_like(q),
            k_scale=1.0, v_scale=1.0, output_gate=gate)

    ref = reference(k, v)
    scale = ref.abs().mean().item()
    res = {"case": name, "rows": rows, "gqa": nq // heads, "page": page, "bytes_eq": byte_match}
    for label, out in (("nvfp4", nvfp4()), ("fp8", fp8_kernel())):
        err = (out.float() - ref).abs()
        cos = F.cosine_similarity(out.float(), ref, dim=-1)
        res[label] = (err.max().item() / scale, err.mean().item() / scale,
                      cos.min().item(), cos.mean().item())
    # The kernel against attention over its own decoded format: fp16 rounding only.
    own = F.cosine_similarity(nvfp4().float(), reference(kq, vq), dim=-1)
    res["self_cos_min"] = own.min().item()
    if args.bench:
        for label, fn in (("nvfp4", nvfp4), ("fp8", fp8_kernel)):
            for _ in range(3):
                fn()
            start, end = torch.cuda.Event(True), torch.cuda.Event(True)
            start.record()
            for _ in range(20):
                fn()
            end.record()
            torch.cuda.synchronize()
            res[f"{label}_us"] = start.elapsed_time(end) / 20 * 1000
    return res


def show(r):
    def fmt(x):
        if isinstance(x, tuple):
            return "(" + ", ".join(f"{y:.4g}" for y in x) + ")"
        return f"{x:.5g}" if isinstance(x, float) else str(x)
    print(" ".join(f"{k}={fmt(v)}" for k, v in r.items()), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kv-dump")
    p.add_argument("--k-global", type=float, default=1.0)
    p.add_argument("--v-global", type=float, default=1.0)
    p.add_argument("--layers", type=int, default=99, help="real layers to test")
    p.add_argument("--bench", action="store_true")
    args = p.parse_args()
    gen = torch.Generator().manual_seed(0)
    results = []
    # (rows, gqa, context, page, prefill): TP4 decode 1/16 streams, TP2 decode, a
    # 4096-row chunked-prefill step over a 40k context, short contexts with partial
    # selections and small pages.
    shapes = [
        (1, 4, 40000, 1872, False),
        (16, 4, 40000, 1872, False),
        (16, 8, 40000, 1872, False),
        (4096, 4, 40000, 1872, True),
        (512, 8, 1200, 16, True),
        (3, 4, 700, 16, False),
    ]
    for kind in ("random", "outlier"):
        for rows, group, context, page, prefill in shapes:
            k, v, q = synthetic(kind, context, rows, group, gen)
            ends = list(range(context - rows + 1, context + 1)) if prefill else [context] * rows
            sel = select(q, k, ends, False, gen)
            r = run_case(f"{kind}/{'prefill' if prefill else 'decode'}", k, v, q, sel, page,
                         prefill, args, gen, args.k_global, args.v_global)
            show(r)
            results.append(r)
    if args.kv_dump:
        dump = torch.load(args.kv_dump)
        for name, d in list(dump["layers"].items())[: args.layers]:
            k, v, q = d["k"], d["v"], d["q"]
            context = k.shape[0]
            # TP4 geometry: 4 query heads on the first KV head; the last Q_ROWS prompt
            # tokens as prefill rows (causal) and as 16 decode rows.
            group = q.shape[1] // k.shape[1]
            q = q[:, :4] if group >= 4 else q
            k, v = k[:, :1], v[:, :1]
            ends = list(range(context - q.shape[0] + 1, context + 1))
            sel = select(q, k, ends, True, gen)
            r = run_case(f"real/{name.split('.')[-3]}/prefill", k, v, q, sel, 1872, True,
                         args, gen, args.k_global, args.v_global)
            show(r)
            results.append(r)
            r = run_case(f"real/{name.split('.')[-3]}/decode", k, v, q[-16:], sel[-16:], 1872,
                         False, args, gen, args.k_global, args.v_global)
            show(r)
            results.append(r)
    failed = [r["case"] for r in results
              # self_cos: fp16 P rounding over 2048 near-uniform keys reaches ~0.998.
              if r["bytes_eq"] < 0.999 or r["self_cos_min"] < 0.995
              or (not r["case"].startswith("outlier") and r["nvfp4"][3] < 0.98)]
    print(f"FAIL {failed}" if failed else "PASS")
    raise SystemExit(int(bool(failed)))


if __name__ == "__main__":
    main()
