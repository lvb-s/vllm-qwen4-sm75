# SPDX-License-Identifier: Apache-2.0
"""Weight-only NVFP4 (W4A16) linear for SM75, replacing Marlin (VLLM_SM75_NVFP4_GEMV=1).

Marlin spends 9-22 us per decode linear on Turing even for sub-MB weights. Here the
checkpoint codes and E4M3 block scales are only reordered (repack(), still 0.5625
bytes per weight) so that one 16-byte load per lane yields an mma.sync m16n8k8 A
fragment; nvfp4_gemv_sm75.cu runs 1..16 rows on tensor cores and larger batches as
fp16 dequant + cuBLAS. Dequantization is exact (see the .cu header); the global
scale is applied to the fp32 accumulator.
"""

import os
from pathlib import Path

import torch

_SRC = Path(__file__).with_name("nvfp4_gemv_sm75.cu")
_LIB = Path(__file__).with_name("nvfp4_gemv_sm75.so")

# Above this many rows the tensor-core kernel re-reads weights per 64-token tile and
# fp16 dequant + cuBLAS wins.
MMA_MAX_M = 64

# (N, K) -> (warps per CTA, k-chunks in flight per warp), swept on 2080 Ti for M = 1, 4, 16
# (Qwen4-35B-A3B dense linears at TP4 and TP2).
DECODE_CONFIGS: dict[tuple[int, int], tuple[int, int]] = {
    (3072, 2048): (8, 1),
    (2304, 2048): (4, 4),
    (2048, 1024): (8, 1),
    (256, 2048): (8, 4),
    (2048, 128): (4, 1),
    (6144, 2048): (4, 1),
    (4608, 2048): (4, 1),
    (2048, 2048): (8, 1),
    (512, 2048): (8, 4),
    (2048, 256): (4, 1),
}


def build(out_dir: Path = _LIB.parent) -> Path:
    """Compile the extension for sm_75 (no GPU needed) and return the .so path."""
    import shutil
    import tempfile

    from torch.utils import cpp_extension

    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.5")
    target = out_dir / _LIB.name
    with tempfile.TemporaryDirectory(prefix="nvfp4_gemv_build_") as build_dir:
        cpp_extension.load(
            name="nvfp4_gemv_sm75",
            sources=[str(_SRC)],
            build_directory=build_dir,
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_75,code=sm_75"],
            is_python_module=False,
            verbose=False,
        )
        shutil.copyfile(Path(build_dir) / _LIB.name, target)
    return target


def _load() -> None:
    if hasattr(torch.ops.sm75_nvfp4, "linear"):
        return
    if _LIB.exists():
        torch.ops.load_library(str(_LIB))
    else:
        build()

    @torch.library.register_fake("sm75_nvfp4::linear")
    def _(x, w, s, g, bias, n, warps, unroll, max_m):
        return x.new_empty((x.shape[0], n))

    @torch.library.register_fake("sm75_nvfp4::gemv")
    def _(x, w, s, g, bias, n, warps, unroll):
        return x.new_empty((x.shape[0], n))

    @torch.library.register_fake("sm75_nvfp4::dequant")
    def _(w, s, g, n, k):
        return w.new_empty((n, k), dtype=torch.float16)


def supported(n: int, k: int) -> bool:
    return n % 16 == 0 and k % 64 == 0


def repack(weight: torch.Tensor, weight_scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """uint8 [N, K/2] codes + e4m3 [N, K/16] scales -> int32 [N*K/8], uint8 [N*K/16]."""
    n, k = weight.shape[0], weight.shape[1] * 2
    assert supported(n, k) and weight.dtype == torch.uint8
    codes = torch.stack([weight & 0xF, weight >> 4], dim=-1).reshape(n, k)
    # row = rt*16 + reg*8 + g, k = kc*64 + c*16 + i*4 + jj*2 + h (mma step j = 2i + jj)
    codes = codes.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    q = torch.arange(8, device=weight.device)
    shifts = 4 * (2 * (q >> 2) + ((q >> 1) & 1)) + 16 * (q & 1)
    words = (codes.reshape(-1, 8).to(torch.int64) << shifts).sum(-1)
    words = torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)
    scales = weight_scale.view(torch.uint8).view(n // 16, 2, 8, k // 64, 4)
    scales = scales.permute(0, 3, 2, 4, 1).contiguous().view(-1)
    return words.contiguous(), scales


def decode_config(n: int, k: int) -> tuple[int, int]:
    cfg = DECODE_CONFIGS.get((n, k))
    if cfg is not None:
        return cfg
    kc = k // 64
    warps = 8 if kc >= 16 else max(2, kc // 2)
    return warps, 2 if kc >= 2 * warps else 1


def enabled() -> bool:
    return os.environ.get("VLLM_SM75_NVFP4_GEMV") == "1"


def prepare_layer(layer: torch.nn.Module) -> bool:
    """Repack an NVFP4 linear in place for apply(); False leaves it to Marlin."""
    from vllm.model_executor.utils import replace_parameter

    n, k = layer.output_size_per_partition, layer.input_size_per_partition
    if not hasattr(layer, "weight_global_scale") or not supported(n, k):
        return False
    bias = getattr(layer, "bias", None)
    if bias is not None and bias.dtype != torch.float16:
        return False
    _load()
    weight, weight_scale = repack(layer.weight.data, layer.weight_scale.data)
    replace_parameter(layer, "weight", weight)
    replace_parameter(layer, "weight_scale", weight_scale)
    replace_parameter(layer, "weight_global_scale",
                      layer.weight_global_scale.data.reshape(1).to(torch.float32))
    layer.sm75_nvfp4_cfg = decode_config(n, k)
    return True


def apply(layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    n, k = layer.output_size_per_partition, layer.input_size_per_partition
    warps, unroll = layer.sm75_nvfp4_cfg
    out = torch.ops.sm75_nvfp4.linear(
        x.reshape(-1, k), layer.weight, layer.weight_scale, layer.weight_global_scale, bias,
        n, warps, unroll, MMA_MAX_M,
    )
    return out.reshape(*x.shape[:-1], n)


class Nvfp4Sm75Linear:
    """Standalone launcher for benchmarks; weight/scales are the outputs of repack()."""

    def __init__(self, n: int, k: int, global_scale: torch.Tensor) -> None:
        _load()
        self.n, self.k = n, k
        self.global_scale = global_scale.reshape(1).to(torch.float32).contiguous()
        self.warps, self.unroll = decode_config(n, k)

    def __call__(self, x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor,
                 bias: torch.Tensor | None = None) -> torch.Tensor:
        out = torch.ops.sm75_nvfp4.linear(
            x.reshape(-1, self.k), weight, weight_scale, self.global_scale, bias,
            self.n, self.warps, self.unroll, MMA_MAX_M,
        )
        return out.reshape(*x.shape[:-1], self.n)
