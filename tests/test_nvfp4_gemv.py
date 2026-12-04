#!/usr/bin/env python3
"""Patched MarlinNvFp4LinearKernel: VLLM_SM75_NVFP4_GEMV=1 vs stock Marlin on one layer.

Run inside an image built with patches/patch_nvfp4_gemv.py:
  python3 tests/test_nvfp4_gemv.py
Checks every batch-size regime, torch.compile(fullgraph, dynamic) and CUDA graph capture.
"""

import os

import torch

from vllm.model_executor.kernels.linear.nvfp4.base import NvFp4LinearLayerConfig
from vllm.model_executor.kernels.linear.nvfp4.marlin import MarlinNvFp4LinearKernel

E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])
N, K = 2304, 2048
dev = torch.device("cuda")
torch.manual_seed(0)
w = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device=dev)
s = (torch.rand(N, K // 16, device=dev) * 440 + 1).to(torch.float8_e4m3fn)
g = torch.tensor(2e-4, device=dev)
codes = torch.stack([w & 0xF, w >> 4], -1).reshape(N, K).long()
w_ref = E2M1.to(dev)[codes] * s.float().repeat_interleave(16, 1) * g


def make_layer(gemv: bool):
    os.environ["VLLM_SM75_NVFP4_GEMV"] = "1" if gemv else "0"
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(w.clone(), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(s.clone(), requires_grad=False)
    layer.weight_global_scale = torch.nn.Parameter(g.clone(), requires_grad=False)
    layer.output_size_per_partition, layer.input_size_per_partition = N, K
    layer.params_dtype = torch.float16
    layer.bias = None
    kernel = MarlinNvFp4LinearKernel(NvFp4LinearLayerConfig())
    kernel.process_weights_after_loading(layer)
    return kernel, layer


km, lm = make_layer(False)
ko, lo = make_layer(True)
assert hasattr(lo, "sm75_nvfp4_cfg") and not hasattr(lm, "sm75_nvfp4_cfg")
print(f"bytes/weight: ours {(lo.weight.nbytes + lo.weight_scale.nbytes) / (N * K):.4f}, "
      f"marlin {(lm.weight.nbytes + lm.weight_scale.nbytes) / (N * K):.4f}")


def rel(a, ref):
    return ((a.float() - ref).abs() / ref.abs().clamp_min(ref.abs().mean())).max().item()


for m in (1, 3, 8, 9, 16, 17, 33, 64, 65, 300):
    x = torch.randn(m, K, device=dev, dtype=torch.float16)
    ref = x.float() @ w_ref.T
    yo, ym = ko.apply_weights(lo, x), km.apply_weights(lm, x)
    print(f"M={m:4d} ours_rel={rel(yo, ref):.1e} marlin_rel={rel(ym, ref):.1e}")
    assert rel(yo, ref) < 4e-3

x3 = torch.randn(2, 3, K, device=dev, dtype=torch.float16)[:, 1:]
assert ko.apply_weights(lo, x3).shape == (2, 2, N)
assert rel(ko.apply_weights(lo, x3), x3.float() @ w_ref.T) < 4e-3

f = torch.compile(lambda x: ko.apply_weights(lo, x), fullgraph=True, dynamic=True)
for m in (1, 100, 7):
    x = torch.randn(m, K, device=dev, dtype=torch.float16)
    assert rel(f(x), x.float() @ w_ref.T) < 4e-3, m
print("torch.compile fullgraph dynamic: ok")

x = torch.randn(4, K, device=dev, dtype=torch.float16)
f(x)
torch.cuda.synchronize()
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    y = f(x)
x.copy_(torch.randn_like(x))
graph.replay()
torch.cuda.synchronize()
assert rel(y, x.float() @ w_ref.T) < 4e-3
print("CUDA graph capture/replay: ok")
