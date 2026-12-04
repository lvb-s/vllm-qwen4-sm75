# SPDX-License-Identifier: Apache-2.0
"""Decode-sized HyperConnection pre pipeline in three Triton kernels (SM75).

Replaces combine+norm -> cuBLAS down GEMM -> hc_silu -> cuBLAS up GEMM ->
hc_gate_mix (5 kernels plus a cuBLAS split-K reduce) for num_tokens <= MAX_M:

1. combine + grouped Gemma RMSNorm, also zeroes the fp32 down workspace;
2. split-K down + block-inject GEMV, fp32 atomics into the workspace;
3. up GEMV with SiLU folded into the prologue and sigmoid gated mean over the
   HC streams in the epilogue; also writes the fp16 injection logits.

The atomics make the down projection's summation order nondeterministic.
"""

import torch

from vllm.triton_utils import tl, triton

# CUDA-core FMAs become the bottleneck above this; from M = 8 cuBLAS tensor-core
# GEMMs win despite the extra kernels.
MAX_M = 4


@triton.jit
def _combine_norm_zero_kernel(
    block_ptr,
    res_ptr,
    inj_ptr,
    w_ptr,
    out_ptr,
    y_ptr,
    ws_ptr,
    stride_block,
    stride_res,
    stride_inj,
    stride_out,
    stride_y,
    HC_DIM: tl.constexpr,
    HC: tl.constexpr,
    HAS_BLOCK: tl.constexpr,
    HAS_INJ: tl.constexpr,
    WS_DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
) -> None:
    HC_PAD: tl.constexpr = triton.next_power_of_2(HC)
    WS_CHUNK: tl.constexpr = WS_DIM // HC
    WS_PAD: tl.constexpr = triton.next_power_of_2(WS_CHUNK)

    pid = tl.program_id(0)
    row = (pid // HC).to(tl.int64)
    stream = pid % HC
    offs_inner = tl.arange(0, BLOCK_SIZE)
    mask_inner = offs_inner < HC_DIM
    offs = stream * HC_DIM + offs_inner

    offs_ws = tl.arange(0, WS_PAD)
    tl.store(
        ws_ptr + row * WS_DIM + stream * WS_CHUNK + offs_ws,
        tl.zeros([WS_PAD], dtype=tl.float32),
        offs_ws < WS_CHUNK,
    )

    x = tl.load(res_ptr + row * stride_res + offs, mask_inner, other=0.0)
    if HAS_BLOCK:
        block = tl.load(
            block_ptr + row * stride_block + offs_inner, mask_inner, other=0.0
        ).to(tl.float32)
        if HAS_INJ:
            offs_hc = tl.arange(0, HC_PAD)
            inj = tl.load(
                inj_ptr + row * stride_inj + offs_hc, offs_hc < HC, other=0.0
            ).to(tl.float32)
            inj = 2.0 * tl.sigmoid(inj / HC)
            block = block * tl.sum(tl.where(offs_hc == stream, inj, 0.0))
        # Round the combine result before the norm like the unfused chain.
        x = (x.to(tl.float32) + block).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + row * stride_out + offs, x, mask_inner)
    w = tl.load(w_ptr + offs, mask_inner, other=0.0)
    x = x.to(tl.float32)
    rrms = tl.rsqrt(tl.sum(x * x) / HC_DIM + EPS)
    y = x * rrms
    y += y * w.to(tl.float32)
    tl.store(y_ptr + row * stride_y + offs, y, mask_inner)


@triton.jit
def _down_splitk_kernel(
    x_ptr,
    w_ptr,
    ws_ptr,
    M,
    stride_x,
    stride_w,
    N_OUT: tl.constexpr,
    WS_DIM: tl.constexpr,
    K_SPLIT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
) -> None:
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N_OUT
    # CUDA-core FMAs into an unreduced accumulator, reduced once at the end:
    # Triton emits no mma for SM75, and its tl.dot fallback is far slower than
    # the weight stream for these skinny tiles.
    acc = tl.zeros([BLOCK_M, BLOCK_N, BLOCK_K], dtype=tl.float32)
    for k0 in tl.static_range(0, K_SPLIT, BLOCK_K):
        offs_k = pid_k * K_SPLIT + k0 + tl.arange(0, BLOCK_K)
        x = tl.load(
            x_ptr + offs_m[:, None] * stride_x + offs_k[None, :],
            mask_m[:, None],
            other=0.0,
        )
        w = tl.load(
            w_ptr + offs_n[:, None] * stride_w + offs_k[None, :],
            mask_n[:, None],
            other=0.0,
        )
        acc += x.to(tl.float32)[:, None, :] * w.to(tl.float32)[None, :, :]
    tl.atomic_add(
        ws_ptr + offs_m[:, None] * WS_DIM + offs_n[None, :],
        tl.sum(acc, axis=2),
        mask_m[:, None] & mask_n[None, :],
        sem="relaxed",
    )


@triton.jit
def _up_gate_mix_kernel(
    ws_ptr,
    w_ptr,
    xn_ptr,
    out_ptr,
    inj_out_ptr,
    M,
    stride_w,
    stride_xn,
    stride_out,
    HC_DIM: tl.constexpr,
    HC: tl.constexpr,
    RANK: tl.constexpr,
    WS_DIM: tl.constexpr,
    HAS_INJ_OUT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
) -> None:
    HC_PAD: tl.constexpr = triton.next_power_of_2(HC)
    pid = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    offs_j = pid * BLOCK_J + tl.arange(0, BLOCK_J)
    mask_j = offs_j < HC_DIM

    if HAS_INJ_OUT:
        if pid == 0:
            offs_hc = tl.arange(0, HC_PAD)
            mask_inj = mask_m[:, None] & (offs_hc < HC)[None, :]
            inj = tl.load(
                ws_ptr + offs_m[:, None] * WS_DIM + RANK + offs_hc[None, :], mask_inj
            )
            tl.store(
                inj_out_ptr + offs_m[:, None] * HC + offs_hc[None, :],
                inj.to(inj_out_ptr.dtype.element_ty),
                mask_inj,
            )

    acc = tl.zeros([BLOCK_M, BLOCK_J], dtype=tl.float32)
    for stream in tl.static_range(HC):
        rows = stream * HC_DIM + offs_j
        gate = tl.zeros([BLOCK_M, BLOCK_J, BLOCK_R], dtype=tl.float32)
        for r0 in tl.static_range(0, RANK, BLOCK_R):
            offs_r = r0 + tl.arange(0, BLOCK_R)
            a = tl.load(
                ws_ptr + offs_m[:, None] * WS_DIM + offs_r[None, :],
                mask_m[:, None],
                other=0.0,
            )
            a = a / HC
            # Round like the unfused chain, which materializes SiLU in fp16.
            a = (a * tl.sigmoid(a)).to(w_ptr.dtype.element_ty).to(tl.float32)
            w = tl.load(
                w_ptr + rows[:, None] * stride_w + offs_r[None, :],
                mask_j[:, None],
                other=0.0,
            )
            gate += a[:, None, :] * w.to(tl.float32)[None, :, :]
        gate = tl.sum(gate, axis=2)
        xn = tl.load(
            xn_ptr + offs_m[:, None] * stride_xn + rows[None, :],
            mask_m[:, None] & mask_j[None, :],
            other=0.0,
        )
        acc += tl.sigmoid(gate) * xn.to(tl.float32)
    acc /= HC
    tl.store(
        out_ptr + offs_m[:, None] * stride_out + offs_j[None, :],
        acc,
        mask_m[:, None] & mask_j[None, :],
    )


# Per BLOCK_M: (BLOCK_N, SPLIT_K, BLOCK_K, num_warps) for the down GEMV and
# (BLOCK_J, BLOCK_R, num_warps) for the up GEMV; tuned on RTX 2080 Ti with
# hidden 2048, hc_count 4, rank 256.
DOWN_CFG = {1: (16, 8, 64, 1), 2: (8, 8, 128, 1), 4: (4, 8, 128, 1)}
UP_CFG = {1: (4, 128, 1), 2: (4, 128, 1), 4: (4, 128, 1)}


def hc_fused_pre(
    hidden_states: torch.Tensor,
    block_output: torch.Tensor | None,
    injection: torch.Tensor | None,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
    w_down: torch.Tensor,
    rank: int,
    w_up: torch.Tensor,
    with_injection: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Fused ``combine_and_mix`` / ``mix`` for one GatedResidual.

    ``w_down`` holds the down rows followed by ``hc_count`` inject rows when
    ``with_injection`` (padding rows beyond them are skipped).
    """
    M, DIM = hidden_states.shape
    hc_dim = DIM // hc_count
    assert 1 <= M <= MAX_M and DIM == hc_count * hc_dim
    assert hidden_states.stride(1) == 1 and norm_weight.numel() == DIM
    assert w_down.stride(1) == 1 and w_up.is_contiguous()
    assert tuple(w_up.shape) == (DIM, rank) and w_down.shape[1] == DIM
    n_out = rank + (hc_count if with_injection else 0)
    ws_dim = triton.cdiv(n_out, hc_count) * hc_count
    block_size = triton.next_power_of_2(hc_dim)

    dev = hidden_states.device
    ws = torch.empty(M, ws_dim, dtype=torch.float32, device=dev)
    xn = torch.empty_like(hidden_states)
    if block_output is not None:
        assert block_output.shape == (M, hc_dim) and block_output.stride(1) == 1
        if injection is not None:
            assert injection.shape == (M, hc_count) and injection.stride(1) == 1
        new_hidden = torch.empty_like(hidden_states)
    else:
        new_hidden = hidden_states
    _combine_norm_zero_kernel[(M * hc_count,)](
        block_output,
        hidden_states,
        injection,
        norm_weight,
        new_hidden,
        xn,
        ws,
        block_output.stride(0) if block_output is not None else 0,
        hidden_states.stride(0),
        injection.stride(0) if injection is not None else 0,
        new_hidden.stride(0),
        xn.stride(0),
        HC_DIM=hc_dim,
        HC=hc_count,
        HAS_BLOCK=block_output is not None,
        HAS_INJ=injection is not None,
        WS_DIM=ws_dim,
        EPS=eps,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )

    block_m = triton.next_power_of_2(M)
    bn, split, bk, nw = DOWN_CFG[block_m]
    k_split = DIM // split
    assert DIM % split == 0 and k_split % bk == 0
    _down_splitk_kernel[(triton.cdiv(n_out, bn), split)](
        xn,
        w_down,
        ws,
        M,
        xn.stride(0),
        w_down.stride(0),
        N_OUT=n_out,
        WS_DIM=ws_dim,
        K_SPLIT=k_split,
        BLOCK_M=block_m,
        BLOCK_N=bn,
        BLOCK_K=bk,
        num_warps=nw,
    )

    block_input = hidden_states.new_empty(M, hc_dim)
    new_injection = (
        hidden_states.new_empty(M, hc_count) if with_injection else None
    )
    bj, br, nw = UP_CFG[block_m]
    _up_gate_mix_kernel[(triton.cdiv(hc_dim, bj),)](
        ws,
        w_up,
        xn,
        block_input,
        new_injection,
        M,
        w_up.stride(0),
        xn.stride(0),
        block_input.stride(0),
        HC_DIM=hc_dim,
        HC=hc_count,
        RANK=rank,
        WS_DIM=ws_dim,
        HAS_INJ_OUT=with_injection,
        BLOCK_M=block_m,
        BLOCK_J=bj,
        BLOCK_R=br,
        num_warps=nw,
    )
    return new_hidden, block_input, new_injection
