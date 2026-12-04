#!/usr/bin/env python3
"""NVFP4 main K/V cache for the Qwen4 QSA layers on SM75 (--kv-cache-dtype=nvfp4).

vLLM only implements an NVFP4 KV cache for FlashInfer's Blackwell kernels. On this
model the paged K/V of the QSA (full-attention) layers is written by
reshape_and_cache_flash and read by the QSA sparse Triton kernel, so qsa_nvfp4_kv.py
adds both halves for NVFP4: a quantizing store kernel and the split-K sparse
attention kernel decoding E2M1/E4M3 on load. Pages hold
D/2 + D/16 bytes per token, head and side (nvfp4_kv_cache_full_dim), 0.5625x fp8.
Other cache dtypes are unchanged.
"""

import shutil
import sys
from pathlib import Path

site = Path(sys.argv[1])
pkg = site / "vllm/models/qwen4_exp/nvidia"
shutil.copyfile(Path(__file__).with_name("qsa_nvfp4_kv.py"), pkg / "ops/qsa_nvfp4_kv.py")


def patch(rel: str, edits: list[tuple[str, str]]) -> None:
    path = site / rel
    text = path.read_text()
    assert "nvfp4_kv" not in text, f"{rel}: already patched"
    for old, new in edits:
        assert text.count(old) == 1, f"{rel}: anchor not found once: {old!r}"
        text = text.replace(old, new)
    path.write_text(text)
    print(f"patched {rel}")


patch(
    "vllm/models/qwen4_exp/nvidia/qsa.py",
    [
        (
            "import os\nfrom collections.abc import Callable, Iterable\n",
            "import os\nfrom collections.abc import Callable, Iterable\n"
            "from dataclasses import replace\n",
        ),
        (
            "from vllm.utils.torch_utils import (\n"
            "    kv_cache_dtype_str_to_dtype,\n"
            ")\n",
            "from vllm.utils.torch_utils import (\n"
            "    kv_cache_dtype_str_to_dtype,\n"
            "    nvfp4_kv_cache_full_dim,\n"
            ")\n",
        ),
        (
            '        "fp8",\n'
            '        "fp8_e4m3",\n'
            "    ]\n"
            "\n"
            "    # The owner writes K/V before calling the sparse attention implementation.\n",
            '        "fp8",\n'
            '        "fp8_e4m3",\n'
            "        # SM75 FP16 only: E2M1 codes + E4M3 block scales, see ops/qsa_nvfp4_kv.py.\n"
            '        "nvfp4",\n'
            "    ]\n"
            "\n"
            "    @classmethod\n"
            '    def customize_spec(cls, spec: "KVCacheSpec") -> "KVCacheSpec":\n'
            "        # One slot per KV head: [K codes | K scales | V codes | V scales].\n"
            "        if spec.state_content_bytes is not None or not spec.kv_quant_mode.is_nvfp4:\n"
            "            return spec\n"
            "        cell = nvfp4_kv_cache_full_dim(spec.head_size)\n"
            "        assert cell == nvfp4_kv_cache_full_dim(spec.head_size_v)\n"
            "        return replace(spec, state_content_bytes=2 * cell)\n"
            "\n"
            "    # The owner writes K/V before calling the sparse attention implementation.\n",
        ),
        (
            '        if kv_cache_dtype not in ("auto", "bfloat16", "fp8", "fp8_e4m3"):\n'
            "            raise NotImplementedError(\n"
            '                "Qwen4Exp QSA requires a BF16 or FP8-e4m3 main KV cache"\n'
            "            )\n",
            "        if kv_cache_dtype not in (\n"
            '            "auto", "bfloat16", "fp8", "fp8_e4m3", "nvfp4"\n'
            "        ):\n"
            "            raise NotImplementedError(\n"
            '                "Qwen4Exp QSA requires a BF16, FP8-e4m3 or NVFP4 main KV cache"\n'
            "            )\n"
            '        if kv_cache_dtype == "nvfp4" and self.dcp_world_size > 1:\n'
            '            raise NotImplementedError("Qwen4Exp QSA NVFP4 KV does not support DCP")\n',
        ),
        (
            '        """Scatter K/V using the same layout and scales as the fused writer."""\n',
            '        """Scatter K/V using the same layout and scales as the fused writer."""\n'
            '        if self.kv_cache_dtype == "nvfp4":\n'
            "            from .ops.qsa_nvfp4_kv import qsa_nvfp4_kv_store\n"
            "\n"
            "            qsa_nvfp4_kv_store(\n"
            "                key,\n"
            "                value,\n"
            "                kv_cache.transpose(1, 2),\n"
            "                slot_mapping,\n"
            "                layer._k_scale_float,\n"
            "                layer._v_scale_float,\n"
            "            )\n"
            "            return\n",
        ),
        (
            "        token_to_req = token_to_req[:num_tokens]\n"
            "        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)\n",
            "        token_to_req = token_to_req[:num_tokens]\n"
            '        if self.kv_cache_dtype == "nvfp4":\n'
            "            from .ops.qsa_nvfp4_kv import qsa_nvfp4_sparse_paged_attention\n"
            "\n"
            "            qsa_nvfp4_sparse_paged_attention(\n"
            "                query[:num_tokens],\n"
            "                kv_cache.transpose(1, 2),\n"
            "                logical_indices,\n"
            "                attn_metadata.block_table,\n"
            "                token_to_req,\n"
            "                use_prefill_config,\n"
            "                output[:num_tokens],\n"
            "                layer._k_scale_float,\n"
            "                layer._v_scale_float,\n"
            "                output_gate[:num_tokens],\n"
            "            )\n"
            "            return output\n"
            "        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)\n",
        ),
        (
            "        if cache_config.cache_dtype not in (\n"
            '            "auto",\n'
            '            "bfloat16",\n'
            '            "fp8",\n'
            '            "fp8_e4m3",\n'
            "        ):\n"
            "            raise NotImplementedError(\n"
            '                "Qwen4Exp QSA requires a BF16 or FP8-e4m3 main KV cache"\n'
            "            )\n",
            "        if cache_config.cache_dtype == \"nvfp4\" and not fp16_sm75:\n"
            "            raise NotImplementedError(\"Qwen4Exp QSA NVFP4 KV is SM75 FP16 only\")\n"
            "        if cache_config.cache_dtype not in (\n"
            '            "auto",\n'
            '            "bfloat16",\n'
            '            "fp8",\n'
            '            "fp8_e4m3",\n'
            '            "nvfp4",\n'
            "        ):\n"
            "            raise NotImplementedError(\n"
            '                "Qwen4Exp QSA requires a BF16, FP8-e4m3 or NVFP4 main KV cache"\n'
            "            )\n",
        ),
    ],
)

patch(
    "vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py",
    [
        (
            "    kv_cache = owner.kv_cache\n"
            "    assert kv_cache.numel()\n"
            "    attention_profiles = warmup_qsa_sparse_paged_attention(\n"
            "        kv_cache,\n"
            "        block_table_for(owner.layer_name),\n"
            "        num_query_heads=owner.num_heads,\n"
            "        selection_width=indexer.output_width,\n"
            "        query_dtype=owner.activation_dtype,\n"
            "        dcp_world_size=owner.impl.dcp_world_size,\n"
            "    )\n",
            "    kv_cache = owner.kv_cache\n"
            "    assert kv_cache.numel()\n"
            '    if owner.kv_cache_dtype == "nvfp4":\n'
            "        from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4_kv import (\n"
            "            warmup_qsa_nvfp4_sparse_paged_attention,\n"
            "        )\n"
            "\n"
            "        attention_profiles = warmup_qsa_nvfp4_sparse_paged_attention(\n"
            "            kv_cache,\n"
            "            block_table_for(owner.layer_name),\n"
            "            num_query_heads=owner.num_heads,\n"
            "            head_dim=owner.head_dim,\n"
            "            selection_width=indexer.output_width,\n"
            "        )\n"
            "    else:\n"
            "        attention_profiles = warmup_qsa_sparse_paged_attention(\n"
            "            kv_cache,\n"
            "            block_table_for(owner.layer_name),\n"
            "            num_query_heads=owner.num_heads,\n"
            "            selection_width=indexer.output_width,\n"
            "            query_dtype=owner.activation_dtype,\n"
            "            dcp_world_size=owner.impl.dcp_world_size,\n"
            "        )\n",
        ),
    ],
)

# The hybrid page alignment sizes attention pages with the first non-SSM backend,
# which for Qwen4 is the QSA indexer's cache, not the QSA owner that packs NVFP4.
patch(
    "vllm/platforms/interface.py",
    [
        (
            "        else:\n"
            "            attn_spec = FullAttentionSpec(\n"
            "                block_size=1,\n"
            "                num_kv_heads=model_config.get_num_kv_heads(parallel_config),\n"
            "                head_size=model_config.get_head_size(),\n"
            "                dtype=kv_cache_dtype,\n"
            "                kv_quant_mode=kv_quant_mode,\n"
            "            )\n"
            "            # customize_spec may read the model config (e.g. Octave's rotary dim).\n"
            "            with set_current_vllm_config(vllm_config):\n"
            "                attn_page_size_1_token = backend_cls.customize_spec(\n",
            "        else:\n"
            "            attn_spec = FullAttentionSpec(\n"
            "                block_size=1,\n"
            "                num_kv_heads=model_config.get_num_kv_heads(parallel_config),\n"
            "                head_size=model_config.get_head_size(),\n"
            "                dtype=kv_cache_dtype,\n"
            "                kv_quant_mode=kv_quant_mode,\n"
            "            )\n"
            "            pack_backend = backend_cls\n"
            "            if kv_quant_mode.is_nvfp4 and (\n"
            '                getattr(model_config.hf_text_config, "model_type", None)\n'
            '                == "qwen4_exp_text"\n'
            "            ):\n"
            "                # Pages are packed by the QSA owner (SM75 nvfp4_kv).\n"
            "                from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSABackend\n"
            "\n"
            "                pack_backend = Qwen4ExpQSABackend\n"
            "            # customize_spec may read the model config (e.g. Octave's rotary dim).\n"
            "            with set_current_vllm_config(vllm_config):\n"
            "                attn_page_size_1_token = pack_backend.customize_spec(\n",
        ),
    ],
)
