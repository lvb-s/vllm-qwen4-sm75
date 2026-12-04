# SPDX-License-Identifier: Apache-2.0
"""NVFP4 main K/V cache for Qwen4Exp QSA on SM75 (--kv-cache-dtype=nvfp4).

Each (token, KV head) cell holds 2 * (D/2 + D/16) bytes:
[K codes | K scales | V codes | V scales]. Codes are E2M1, two per byte (dim 2i in
the low nibble, dim 2i + 1 in the high one); scales are E4M3, one per 16 dims. A
value is code * scale * global, with one fp32 global scale per layer for K and V.

Turing has no FP4/FP8 conversions, so both directions are bit arithmetic. The
attention kernel decodes the low and high nibbles into separate even-dim and odd-dim
fp16 tiles and runs two half-width dots against Q loaded in the same dim order, so
nothing has to be interleaved in registers.
"""

from __future__ import annotations

import torch

from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    TritonWarmupTensor,
    triton_scalar_specialization_rep,
)
from vllm.triton_utils import tl, triton

from .qsa import _qsa_merge_splitk_kernel, _select_config

# E2M1 bits as fp16 are value * 2^-14 and E4M3 bits as fp16 are scale * 2^-8; the
# kernel lifts the scale by 2^15, so decoded elements are value * scale * 2^-7.
_DECODE_SCALE = 128.0


def nvfp4_kv_cell_bytes(head_dim: int) -> int:
    """Bytes of one K or V row: packed codes plus block scales."""
    return head_dim // 2 + head_dim // 16


@triton.jit
def _e4m3_encode(scale):
    """Round-to-nearest E4M3 code of a scale in [0, 448]."""
    bits = scale.to(tl.int32, bitcast=True)
    rounded = bits + 0x7FFFF + ((bits >> 20) & 1)
    normal = (((rounded >> 23) - 120) << 3) | ((rounded >> 20) & 7)
    # Subnormals step by 2^-9; a carry to 8 is the smallest normal, 2^-6.
    subnormal = tl.floor(scale * 512.0 + 0.5).to(tl.int32)
    return tl.minimum(tl.where(scale < 0.015625, subnormal, normal), 0x7E)


@triton.jit
def _quantize_row(x, inv_global, HEAD_DIM: tl.constexpr):
    blocks = tl.reshape(x * inv_global, (HEAD_DIM // 16, 16))
    amax = tl.max(tl.abs(blocks), axis=1)
    scale_code = _e4m3_encode(tl.minimum(amax / 6.0, 448.0))
    # Quantize against the stored scale, not the exact one.
    scale = (scale_code << 7).to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
    scaled = blocks * tl.where(scale > 0, 1.0 / (scale * 256.0), 0.0)[:, None]
    mag = tl.abs(scaled)
    # Nearest E2M1 magnitude code, ties to even mantissa.
    code = (
        (mag > 0.25).to(tl.int32)
        + (mag >= 0.75).to(tl.int32)
        + (mag > 1.25).to(tl.int32)
        + (mag >= 1.75).to(tl.int32)
        + (mag > 2.5).to(tl.int32)
        + (mag >= 3.5).to(tl.int32)
        + (mag > 5.0).to(tl.int32)
    )
    code = tl.where(scaled < 0, code | 8, code)
    low, high = tl.split(tl.reshape(code, (HEAD_DIM // 2, 2)))
    return (low | (high << 4)).to(tl.uint8), scale_code.to(tl.uint8)


@triton.jit
def _qsa_nvfp4_kv_store_kernel(
    key_ptr,
    value_ptr,
    cache_ptr,
    slot_mapping_ptr,
    stride_key_token,
    stride_key_head,
    stride_value_token,
    stride_value_head,
    stride_cache_block,
    stride_cache_token,
    stride_cache_head,
    inv_k_global,
    inv_v_global,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
) -> None:
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    slot = tl.load(slot_mapping_ptr + token).to(tl.int64)
    if slot < 0:
        return
    HALF: tl.constexpr = HEAD_DIM // 2
    NUM_BLOCKS: tl.constexpr = HEAD_DIM // 16
    CELL: tl.constexpr = HALF + NUM_BLOCKS
    cell = (
        cache_ptr
        + (slot // PAGE_SIZE) * stride_cache_block
        + (slot % PAGE_SIZE) * stride_cache_token
        + head * stride_cache_head
    )
    dims = tl.arange(0, HEAD_DIM)
    bytes_offsets = tl.arange(0, HALF)
    scale_offsets = HALF + tl.arange(0, NUM_BLOCKS)

    key = tl.load(key_ptr + token * stride_key_token + head * stride_key_head + dims)
    codes, scales = _quantize_row(key.to(tl.float32), inv_k_global, HEAD_DIM)
    tl.store(cell + bytes_offsets, codes)
    tl.store(cell + scale_offsets, scales)

    value = tl.load(
        value_ptr + token * stride_value_token + head * stride_value_head + dims
    )
    codes, scales = _quantize_row(value.to(tl.float32), inv_v_global, HEAD_DIM)
    tl.store(cell + CELL + bytes_offsets, codes)
    tl.store(cell + CELL + scale_offsets, scales)


def qsa_nvfp4_kv_store(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_global: float,
    v_global: float,
) -> None:
    """Quantize key/value [tokens, heads, D] into the [blocks, page, heads, C] cache."""
    num_tokens, num_heads, head_dim = key.shape
    assert value.shape == key.shape and kv_cache.dtype == torch.uint8
    assert kv_cache.shape[2] == num_heads
    assert kv_cache.shape[3] == 2 * nvfp4_kv_cell_bytes(head_dim)
    assert key.stride(2) == value.stride(2) == kv_cache.stride(3) == 1
    num_tokens = min(num_tokens, slot_mapping.shape[0])
    if not num_tokens:
        return
    _qsa_nvfp4_kv_store_kernel[(num_tokens, num_heads)](
        key,
        value,
        kv_cache,
        slot_mapping,
        key.stride(0),
        key.stride(1),
        value.stride(0),
        value.stride(1),
        kv_cache.stride(0),
        kv_cache.stride(1),
        kv_cache.stride(2),
        1.0 / k_global,
        1.0 / v_global,
        PAGE_SIZE=kv_cache.shape[1],
        HEAD_DIM=head_dim,
        num_warps=1,
    )


@triton.jit
def _decode_nibbles(packed, scale_codes):
    """E2M1 low / high nibbles times their E4M3 block scale, as fp16 * 2^-7.

    E4M3 bits << 7 are the fp16 of scale * 2^-8, lifted by 2^15 (<= 57344). A
    nibble's magnitude bits at fp16 bits 9..11 and its sign at bit 15 give the fp16
    of value * 2^-14. The asm spreads four code bytes to 16-bit lanes (prmt), shifts
    each nibble into place (low by 9, high by 5; sign 3 further) and multiplies by
    the lane's scale; pack=4 maps element k to byte k of $4 and half k of ($5, $6).
    """
    scale = (scale_codes.to(tl.int16) << 7).to(tl.float16, bitcast=True)
    scale = scale * tl.full((), 32768.0, tl.float16)
    scale = tl.broadcast_to(scale, packed.shape)
    return tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b32 zero, a0, a1, x, y;
        mov.b32 zero, 0;
        prmt.b32 a0, $4, zero, 0x4140;
        prmt.b32 a1, $4, zero, 0x4342;
        shl.b32 x, a0, 9;
        shl.b32 y, a0, 12;
        and.b32 x, x, 0x0E000E00;
        and.b32 y, y, 0x80008000;
        or.b32 x, x, y;
        mul.rn.f16x2 $0, x, $5;
        shl.b32 x, a1, 9;
        shl.b32 y, a1, 12;
        and.b32 x, x, 0x0E000E00;
        and.b32 y, y, 0x80008000;
        or.b32 x, x, y;
        mul.rn.f16x2 $1, x, $6;
        shl.b32 x, a0, 5;
        shl.b32 y, a0, 8;
        and.b32 x, x, 0x0E000E00;
        and.b32 y, y, 0x80008000;
        or.b32 x, x, y;
        mul.rn.f16x2 $2, x, $5;
        shl.b32 x, a1, 5;
        shl.b32 y, a1, 8;
        and.b32 x, x, 0x0E000E00;
        and.b32 y, y, 0x80008000;
        or.b32 x, x, y;
        mul.rn.f16x2 $3, x, $6;
        }
        """,
        constraints="=r,=r,=r,=r,r,r,r",
        args=[packed, scale],
        dtype=(tl.float16, tl.float16),
        is_pure=True,
        pack=4,
    )


@triton.jit(do_not_specialize=["num_rows", "num_requests"])
def _qsa_nvfp4_sparse_paged_gqa_splitk_kernel(
    q_ptr,
    kv_cache_ptr,
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    softmax_scale,
    output_scale,
    output_gate_ptr,
    stride_q_row,
    stride_q_head,
    stride_kv_block,
    stride_kv_token,
    stride_kv_head,
    stride_indices_row,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    """_qsa_sparse_paged_gqa_splitk_kernel over an NVFP4 cache (no LSE output)."""
    HALF: tl.constexpr = HEAD_DIM // 2
    NUM_BLOCKS: tl.constexpr = HEAD_DIM // 16
    CELL: tl.constexpr = HALF + NUM_BLOCKS
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    valid_count = tl.load(indices_ptr + row * stride_indices_row + TOPK)

    head_offsets = tl.arange(0, BLOCK_M)
    half_offsets = tl.arange(0, HALF)
    even_dims = 2 * half_offsets
    column_offsets = tl.arange(0, BLOCK_N)
    block_offsets = tl.arange(0, NUM_BLOCKS)
    byte_offsets = tl.arange(0, 8)
    first_head = kv_head * GROUP_SIZE
    head_mask = head_offsets[:, None] < GROUP_SIZE
    q_rows = q_ptr + row * stride_q_row + (first_head + head_offsets[:, None]) * stride_q_head
    query_even = tl.load(q_rows + even_dims[None, :], mask=head_mask, other=0.0)
    query_odd = tl.load(q_rows + even_dims[None, :] + 1, mask=head_mask, other=0.0)

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_even = tl.zeros((BLOCK_M, HALF), dtype=tl.float32)
    acc_odd = tl.zeros((BLOCK_M, HALF), dtype=tl.float32)
    score_scale = softmax_scale * 1.4426950408889634

    tile_end = tl.minimum(NUM_TILES, tl.cdiv(tl.minimum(valid_count, TOPK), BLOCK_N))

    for tile in range(split_id, tile_end, NUM_SPLITS):
        columns = tile * BLOCK_N + column_offsets
        logical_token = tl.load(
            indices_ptr + row * stride_indices_row + columns,
            mask=columns < TOPK,
            other=-1,
        )
        safe_token = tl.maximum(logical_token, 0)
        logical_page = safe_token // PAGE_SIZE
        page_offset = safe_token % PAGE_SIZE
        valid = (
            (request >= 0)
            & (request < num_requests)
            & (logical_token >= 0)
            & (logical_page < PAGE_TABLE_WIDTH)
        )
        physical_page = tl.load(
            block_table_ptr
            + safe_request * stride_table_req
            + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),
            mask=valid,
            other=-1,
        )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        cells = (
            kv_cache_ptr
            + tl.maximum(physical_page, 0).to(tl.int64) * stride_kv_block
            + page_offset * stride_kv_token
            + kv_head * stride_kv_head
        )

        # K as [byte, token], V as [token, byte]; the scale byte of byte i is i // 8.
        key_cells = cells[None, :]
        key_mask = valid[None, :]
        key_codes = tl.load(key_cells + half_offsets[:, None], mask=key_mask, other=0)
        key_scales = tl.load(
            key_cells + HALF + half_offsets[:, None] // 8, mask=key_mask, other=0
        )
        keys_even, keys_odd = _decode_nibbles(key_codes, key_scales)
        value_cells = cells[:, None] + CELL
        value_mask = valid[:, None]
        value_codes = tl.load(value_cells + half_offsets[None, :], mask=value_mask, other=0)
        value_scales = tl.load(
            value_cells + HALF + half_offsets[None, :] // 8, mask=value_mask, other=0
        )
        values_even, values_odd = _decode_nibbles(value_codes, value_scales)

        scores = tl.dot(query_odd, keys_odd, acc=tl.dot(query_even, keys_even))
        scores *= score_scale
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        p16 = probabilities.to(tl.float16)
        acc_even = tl.dot(p16, values_even, acc=acc_even * alpha[:, None])
        acc_odd = tl.dot(p16, values_odd, acc=acc_odd * alpha[:, None])
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    inv_normalizer = output_scale / tl.maximum(normalizer, 1.0e-20)
    out_even = tl.where(has_values[:, None], acc_even * inv_normalizer[:, None], 0.0)
    out_odd = tl.where(has_values[:, None], acc_odd * inv_normalizer[:, None], 0.0)
    if NUM_SPLITS == 1:
        gate_rows = (
            output_gate_ptr
            + row * stride_output_gate_row
            + (first_head + head_offsets[:, None]) * stride_output_gate_head
        )
        out_rows = (
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
        )
        # Round to the output dtype before the gate, as the unfused path does.
        out_dtype = output_ptr.dtype.element_ty
        gate_even = tl.load(gate_rows + even_dims[None, :], mask=head_mask, other=0.0)
        gate_odd = tl.load(gate_rows + even_dims[None, :] + 1, mask=head_mask, other=0.0)
        tl.store(
            out_rows + even_dims[None, :],
            out_even.to(out_dtype).to(tl.float32) * tl.sigmoid(gate_even.to(tl.float32)),
            mask=head_mask,
        )
        tl.store(
            out_rows + even_dims[None, :] + 1,
            out_odd.to(out_dtype).to(tl.float32) * tl.sigmoid(gate_odd.to(tl.float32)),
            mask=head_mask,
        )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        partial_row = (split_id * num_rows + row).to(tl.int64)
        partial_rows = (
            partial_output_ptr
            + (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None])
            * HEAD_DIM
        )
        tl.store(partial_rows + even_dims[None, :], out_even, mask=head_mask)
        tl.store(partial_rows + even_dims[None, :] + 1, out_odd, mask=head_mask)
        tl.store(
            partial_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + head_offsets,
            partial_lse,
            mask=head_offsets < GROUP_SIZE,
        )


def _nvfp4_config(
    num_rows: int, num_kv_heads: int, use_prefill_config: bool, selection_width: int
) -> tuple[int, int, int, int]:
    return _select_config(
        num_rows, num_kv_heads, use_prefill_config, selection_width, True
    )


def qsa_nvfp4_sparse_paged_attention(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    use_prefill_config: bool,
    out: torch.Tensor,
    k_global: float,
    v_global: float,
    output_gate: torch.Tensor,
) -> torch.Tensor:
    """qsa_sparse_paged_attention over a [blocks, page, heads, C] NVFP4 cache."""
    num_rows, num_query_heads, head_dim = q.shape
    num_kv_heads = kv_cache.shape[2]
    assert q.dtype == torch.float16 and kv_cache.dtype == torch.uint8
    assert kv_cache.shape[3] == 2 * nvfp4_kv_cell_bytes(head_dim)
    assert head_dim >= 32 and (head_dim & (head_dim - 1)) == 0
    assert num_query_heads % num_kv_heads == 0
    assert logical_indices.dtype == block_table.dtype == token_to_req.dtype == torch.int32
    assert logical_indices.shape[0] == num_rows and logical_indices.shape[1] >= 2
    assert q.stride(2) == kv_cache.stride(3) == out.stride(2) == 1
    assert logical_indices.stride(1) == block_table.stride(1) == 1
    assert token_to_req.stride(0) == 1
    assert out.shape == q.shape and out.dtype == q.dtype
    assert output_gate.is_contiguous()
    gate = output_gate.view_as(q)
    if not num_rows:
        return out

    group_size = num_query_heads // num_kv_heads
    selection_width = logical_indices.shape[1] - 1
    block_n, num_warps, num_tiles, num_splits = _nvfp4_config(
        num_rows, num_kv_heads, use_prefill_config, selection_width
    )
    if num_splits == 1:
        partial_output = partial_lse = out
    else:
        partial_output = torch.empty(
            (num_splits, *q.shape), dtype=torch.float32, device=q.device
        )
        partial_lse = torch.empty(
            (num_splits, num_rows, num_query_heads), dtype=torch.float32, device=q.device
        )
    _qsa_nvfp4_sparse_paged_gqa_splitk_kernel[(num_rows, num_kv_heads, num_splits)](
        q,
        kv_cache,
        logical_indices,
        block_table,
        token_to_req,
        partial_output,
        partial_lse,
        out,
        head_dim**-0.5 * k_global * _DECODE_SCALE,
        v_global * _DECODE_SCALE,
        gate,
        q.stride(0),
        q.stride(1),
        kv_cache.stride(0),
        kv_cache.stride(1),
        kv_cache.stride(2),
        logical_indices.stride(0),
        block_table.stride(0),
        out.stride(0),
        out.stride(1),
        gate.stride(0),
        gate.stride(1),
        num_rows,
        kv_cache.shape[0],
        block_table.shape[0],
        TOPK=selection_width,
        PAGE_SIZE=kv_cache.shape[1],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        GROUP_SIZE=group_size,
        HEAD_DIM=head_dim,
        NUM_QUERY_HEADS=num_query_heads,
        NUM_SPLITS=num_splits,
        NUM_TILES=num_tiles,
        BLOCK_M=triton.next_power_of_2(group_size),
        BLOCK_N=block_n,
        num_warps=num_warps,
        num_stages=2,
    )
    if num_splits > 1:
        _qsa_merge_splitk_kernel[(num_rows, num_query_heads)](
            partial_output,
            partial_lse,
            out,
            gate,
            out.stride(0),
            out.stride(1),
            gate.stride(0),
            gate.stride(1),
            num_rows,
            None,
            HEAD_DIM=head_dim,
            NUM_QUERY_HEADS=num_query_heads,
            NUM_SPLITS=num_splits,
            BLOCK_SPLITS=triton.next_power_of_2(num_splits),
            APPLY_GATE=True,
            num_warps=2,
            num_stages=1,
        )
    return out


def warmup_qsa_nvfp4_sparse_paged_attention(
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    *,
    num_query_heads: int,
    head_dim: int,
    selection_width: int,
) -> tuple[tuple[int, int, int], ...]:
    """Compile every split-K/merge specialization the NVFP4 dispatch can pick."""
    cache = kv_cache.transpose(1, 2)
    num_kv_heads = cache.shape[2]
    group_size = num_query_heads // num_kv_heads
    profiles = {
        _nvfp4_config(num_rows, num_kv_heads, use_prefill_config, selection_width)
        for num_rows in range(1, 8193)
        for use_prefill_config in (False, True)
    }
    num_rows = num_requests = 16
    qkv_shape = (num_rows, num_query_heads, head_dim)
    q_ptr = TritonWarmupTensor(torch.float16, shape=qkv_shape)
    cache_ptr = TritonWarmupTensor(
        torch.uint8, shape=tuple(cache.shape), strides=tuple(cache.stride())
    )
    indices_ptr = TritonWarmupTensor(torch.int32, shape=(num_rows, selection_width + 1))
    block_table_ptr = TritonWarmupTensor(
        block_table.dtype,
        shape=tuple(block_table.shape),
        strides=tuple(block_table.stride()),
    )
    token_to_req_ptr = TritonWarmupTensor(torch.int32)
    output_ptr = TritonWarmupTensor(torch.float16, shape=qkv_shape)
    output_gate_ptr = TritonWarmupTensor(torch.float16, shape=qkv_shape)
    head_stride = head_dim
    row_stride = num_query_heads * head_dim
    num_cache_blocks = triton_scalar_specialization_rep(cache.shape[0])

    warmed = []
    for block_n, warps, num_tiles, num_splits in sorted(profiles):
        if num_splits == 1:
            partial_output_ptr = partial_lse_ptr = output_ptr
        else:
            partial_output_ptr = TritonWarmupTensor(
                torch.float32, shape=(num_splits, *qkv_shape)
            )
            partial_lse_ptr = TritonWarmupTensor(
                torch.float32, shape=(num_splits, num_rows, num_query_heads)
            )
        _qsa_nvfp4_sparse_paged_gqa_splitk_kernel.warmup(
            q_ptr,
            cache_ptr,
            indices_ptr,
            block_table_ptr,
            token_to_req_ptr,
            partial_output_ptr,
            partial_lse_ptr,
            output_ptr,
            1.0,
            1.0,
            output_gate_ptr,
            row_stride,
            head_stride,
            cache.stride(0),
            cache.stride(1),
            cache.stride(2),
            selection_width + 1,
            block_table.stride(0),
            row_stride,
            head_stride,
            row_stride,
            head_stride,
            num_rows,
            num_cache_blocks,
            num_requests,
            TOPK=selection_width,
            PAGE_SIZE=cache.shape[1],
            PAGE_TABLE_WIDTH=block_table.shape[1],
            GROUP_SIZE=group_size,
            HEAD_DIM=head_dim,
            NUM_QUERY_HEADS=num_query_heads,
            NUM_SPLITS=num_splits,
            NUM_TILES=num_tiles,
            BLOCK_M=triton.next_power_of_2(group_size),
            BLOCK_N=block_n,
            num_warps=warps,
            num_stages=2,
            grid=(num_rows, num_kv_heads, num_splits),
        )
        if num_splits > 1:
            _qsa_merge_splitk_kernel.warmup(
                partial_output_ptr,
                partial_lse_ptr,
                output_ptr,
                output_gate_ptr,
                row_stride,
                head_stride,
                row_stride,
                head_stride,
                num_rows,
                None,
                HEAD_DIM=head_dim,
                NUM_QUERY_HEADS=num_query_heads,
                NUM_SPLITS=num_splits,
                BLOCK_SPLITS=triton.next_power_of_2(num_splits),
                APPLY_GATE=True,
                num_warps=2,
                num_stages=1,
                grid=(num_rows, num_query_heads),
            )
        warmed.append((block_n, num_splits, warps))
    return tuple(warmed)
