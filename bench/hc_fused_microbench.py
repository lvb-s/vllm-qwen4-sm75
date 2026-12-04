#!/usr/bin/env python3
"""Microbenchmark: one Qwen4Exp GatedResidual combine_and_mix, stock vs hc_fused.

Real shapes (hidden 2048, hc_count 4, lowrank 256, fp16), random weights,
LAYERS distinct modules chained so weights never sit in L2. Time is per call
inside a CUDA graph; a decoder layer makes two such calls. Needs vLLM with
patches/patch_hc_fused.py applied (inside the image, GPU 0 only):

    python3 patches/patch_hc_fused.py "$site" && python3 bench/hc_fused_microbench.py
"""

import torch

from vllm.config import VllmConfig, set_current_vllm_config  # noqa: E402
from vllm.distributed import (  # noqa: E402
    init_distributed_environment,
    initialize_model_parallel,
)

HIDDEN, HC, RANK, EPS = 2048, 4, 256, 1e-6
LAYERS = 16
REPLAYS = 200


def build(use_combine):
    from vllm.models.qwen4_exp.nvidia.hyperconnection import (
        GatedResidual,
        HyperConnectionConfig,
    )

    cfg = HyperConnectionConfig(
        hc_count=HC,
        hidden_size=HIDDEN,
        params_dtype=torch.float16,
        hc_lowrank=RANK,
        rms_norm_eps=EPS,
        hc_per_branch_norm=True,
    )
    m = GatedResidual(cfg, use_combine=use_combine).cuda()
    with torch.no_grad():
        m.hc_norm.weight.normal_(0, 0.1)
        down = (
            m.input_mix_weight_down_block_inject.weight
            if use_combine
            else m.input_mix_weight_down.weight
        )
        down.normal_(0, (HC * HIDDEN) ** -0.5)
        if use_combine:
            down[RANK + HC :].zero_()
            down[RANK : RANK + HC].mul_(4.0)
        m.input_mix_weight_up.weight.normal_(0, 2 * RANK**-0.5)
    return m


def down_weight(m):
    return (
        m.input_mix_weight_down_block_inject.weight
        if m.use_combine
        else m.input_mix_weight_down.weight
    )


def call(m, h, bo, inj, use_fused):
    m._use_sm75_hc_fused = use_fused
    if bo is None:
        return m.mix(h)
    return m.combine_and_mix(h, bo, inj)


def stock(m, h, bo, inj):
    return call(m, h, bo, inj, False)


def fused(m, h, bo, inj):
    return call(m, h, bo, inj, True)


def reference(m, h, bo, inj):
    """fp32 math of the stock chain without the intermediate fp16 rounding."""
    h = h.float()
    if bo is not None:
        bo = bo.float()
        if inj is None:
            h = h + bo.repeat(1, HC)
        else:
            g = 2 * torch.sigmoid(inj.float() / HC)
            h = (h.view(-1, HC, HIDDEN) + g[:, :, None] * bo[:, None, :]).flatten(1)
    hs = h.view(-1, HC, HIDDEN)
    xn = hs * torch.rsqrt(hs.square().mean(-1, keepdim=True) + EPS)
    xn = (xn.flatten(1) * (1 + m.hc_norm.weight.float()))
    d = xn @ down_weight(m).float().t()
    lr = d[:, :RANK] / HC
    lr = lr * torch.sigmoid(lr)
    gate = lr @ m.input_mix_weight_up.weight.float().t()
    out = (torch.sigmoid(gate) * xn).view(-1, HC, HIDDEN).mean(1)
    new_inj = d[:, RANK : RANK + HC] if m.use_combine else None
    return h, out, new_inj


def err(a, b):
    a, b = a.float(), b.float()
    d = (a - b).abs()
    return d.max().item(), (d.max() / b.abs().max()).item()


def chain(fn, mods, n):
    torch.manual_seed(n)
    h = torch.randn(n, HC * HIDDEN, device="cuda", dtype=torch.float16)
    bo = torch.randn(n, HIDDEN, device="cuda", dtype=torch.float16)
    inj = torch.randn(n, HC, device="cuda", dtype=torch.float16)

    def run():
        x, b, i = h, bo, inj
        for m in mods:
            x, b, i = fn(m, x, b, i)
        return b

    return run


def time_graph(run):
    run()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run()
    for _ in range(10):
        g.replay()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(REPLAYS):
        g.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1e3 / REPLAYS / LAYERS


def count_kernels(fn, m, n):
    run = chain(fn, [m], n)
    run()
    torch.cuda.synchronize()
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        run()
        torch.cuda.synchronize()
    names = [
        e.name[:70] for e in prof.events()
        if e.device_type == torch.autograd.DeviceType.CUDA and "Memcpy" not in e.name
        and "Memset" not in e.name
    ]
    return len(names), sorted(set(names))


def main():
    init_distributed_environment(
        world_size=1, rank=0, local_rank=0,
        distributed_init_method="file:///tmp/fuse_dist_init", backend="nccl",
    )
    initialize_model_parallel(1)
    torch.manual_seed(0)
    mods = [build(True) for _ in range(LAYERS)]
    final = build(False)

    print("numerics (fused vs stock / stock vs fp32 ref / fused vs fp32 ref), max abs, rel to max|ref|")
    for n in (1, 2, 4):
        torch.manual_seed(100 + n)
        h = torch.randn(n, HC * HIDDEN, device="cuda", dtype=torch.float16)
        bo = torch.randn(n, HIDDEN, device="cuda", dtype=torch.float16)
        inj = torch.randn(n, HC, device="cuda", dtype=torch.float16)
        for name, m, args in (
            ("combine_and_mix", mods[0], (h, bo, inj)),
            ("combine_and_mix(no inj)", mods[0], (h, bo, None)),
            ("mix", mods[0], (h, None, None)),
            ("final mixer", final, (h, bo, inj)),
        ):
            s, f, r = stock(m, *args), fused(m, *args), reference(m, *args)
            for k, label in enumerate(("hidden", "block_input", "injection")):
                if s[k] is None:
                    continue
                print(
                    f"  M={n:2d} {name:24s} {label:11s} "
                    f"f-s {err(f[k], s[k])[0]:.2e}/{err(f[k], s[k])[1]:.1e}  "
                    f"s-r {err(s[k], r[k])[0]:.2e}/{err(s[k], r[k])[1]:.1e}  "
                    f"f-r {err(f[k], r[k])[0]:.2e}/{err(f[k], r[k])[1]:.1e}"
                )

    print("\nper GatedResidual.combine_and_mix call, CUDA graph, distinct weights per call")
    print(f"{'M':>3} {'stock us':>9} {'fused us':>9} {'stock kern':>10} {'fused kern':>10}")
    for n in (1, 2, 4, 8, 16):
        ts = time_graph(chain(stock, mods, n))
        tf = time_graph(chain(fused, mods, n))
        ks, names_s = count_kernels(stock, mods[0], n)
        kf, names_f = count_kernels(fused, mods[0], n)
        print(f"{n:3d} {ts:9.2f} {tf:9.2f} {ks:10d} {kf:10d}")
        if n in (1, 4):
            print("     stock kernels:", *names_s, sep="\n       ")
            print("     fused kernels:", *names_f, sep="\n       ")


if __name__ == "__main__":
    with set_current_vllm_config(VllmConfig()):
        main()
