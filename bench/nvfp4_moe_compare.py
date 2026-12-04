#!/usr/bin/env python3
"""Report-only: routed-expert decode, fused_marlin_moe vs top-k launches of nvfp4_gemv.

Qwen4-35B-A3B experts: 256 experts, top-8, moe_intermediate 512, hidden 2048 (TP shards
the intermediate dim). Ours = per selected expert gate_up GEMV + silu_and_mul + down GEMV,
i.e. 2 * top_k + 1 launches without a grouped kernel.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "patches"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nvfp4_gemv as G  # noqa: E402
from nvfp4_gemv_microbench import graph_us  # noqa: E402
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe  # noqa: E402
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (  # noqa: E402
    prepare_nvfp4_moe_layer_for_marlin,
)
from vllm.scalar_type import scalar_types  # noqa: E402

E, TOPK, H = 256, 8, 2048
tp = int(sys.argv[1]) if len(sys.argv) > 1 else 4
I = 512 // tp
dev = torch.device("cuda")
torch.manual_seed(0)
G._load()


def q(n, k):
    return (torch.randint(0, 256, (E, n, k // 2), dtype=torch.uint8, device=dev),
            (torch.rand(E, n, k // 16, device=dev) * 440 + 1).to(torch.float8_e4m3fn))


w13, s13 = q(2 * I, H)
w2, s2 = q(H, I)
g = torch.full((E,), 2e-4, device=dev)
layer = SimpleNamespace(num_experts=E, hidden_size=H, intermediate_size_per_partition=I,
                        params_dtype=torch.float16)
mw13, ms13, mg13, mw2, ms2, mg2 = prepare_nvfp4_moe_layer_for_marlin(
    layer, w13, s13, g.clone(), w2, s2, g.clone(), True)
p13 = [G.repack(w13[e], s13[e]) for e in range(E)]
p2 = [G.repack(w2[e], s2[e]) for e in range(E)]
op13, op2 = G.Nvfp4Sm75Linear(2 * I, H, g[0]), G.Nvfp4Sm75Linear(H, I, g[0])

print(f"tp={tp} experts={E} top{TOPK} I/rank={I}")
for m in (1, 2, 4):
    x = torch.randn(m, H, device=dev, dtype=torch.float16)
    sets = [torch.randperm(E, device=dev)[: m * TOPK].view(m, TOPK).int() for _ in range(8)]
    tw = torch.softmax(torch.randn(m, TOPK, device=dev), -1)

    def marlin(ids):
        return fused_marlin_moe(x, mw13, mw2, None, None, ms13, ms2, tw, ids,
                                scalar_types.float4_e2m1f.id, global_num_experts=E,
                                global_scale1=mg13, global_scale2=mg2)

    def ours(ids_host):
        # Host-side expert ids: an upper bound for a grouped kernel reading ids on device.
        out = torch.zeros(m, H, device=dev, dtype=torch.float16)
        for t in range(m):
            for j in range(TOPK):
                e = int(ids_host[t, j])
                h = op13(x[t:t + 1], *p13[e])
                a = torch.nn.functional.silu(h[:, :I]) * h[:, I:]
                out[t:t + 1] += op2(a, *p2[e]) * tw[t, j]
        return out

    t_m = graph_us([lambda ids=ids: marlin(ids) for ids in sets])
    t_o = graph_us([lambda ih=ids.cpu(): ours(ih) for ids in sets])
    print(f"M={m}: fused_marlin_moe {t_m:.1f} us, per-expert nvfp4_gemv {t_o:.1f} us "
          f"({2 * TOPK * m} GEMV launches)")
