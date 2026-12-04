#!/usr/bin/env python3
"""Opt-in fused HyperConnection pre pipeline for decode (VLLM_SM75_HC_FUSED=1).

Each GatedResidual mix / combine_and_mix runs combine+norm, a cuBLAS down GEMM
(+ split-K reduce), hc_silu, a cuBLAS up GEMM and hc_gate_mix: 5-6 kernels, 80+
calls per decode step. For 1..4 tokens hc_fused.py does the same in 3 Triton
kernels. Larger batches keep the stock path: without Triton mma on SM75 the
fused GEMVs run on CUDA cores and lose to cuBLAS from 8 tokens.
"""

import shutil
import sys
from pathlib import Path

site = Path(sys.argv[1])
pkg = site / "vllm/models/qwen4_exp/nvidia"
shutil.copyfile(Path(__file__).with_name("hc_fused.py"), pkg / "ops/hc_fused.py")

rel = "vllm/models/qwen4_exp/nvidia/hyperconnection.py"
path = site / rel
text = path.read_text()
assert "VLLM_SM75_HC_FUSED" not in text, f"{rel}: already patched"
edits = [
    (
        "import torch\nfrom torch import nn\n",
        "import os\n\nimport torch\nfrom torch import nn\n",
    ),
    (
        "from .ops.hc import (\n",
        "from .ops.hc_fused import MAX_M as HC_FUSED_MAX_M\n"
        "from .ops.hc_fused import hc_fused_pre\n"
        "from .ops.hc import (\n",
    ),
    (
        "            hc_up_gate_mix_supported(self.input_mix_weight_up.weight, self.hc_count)\n"
        "        )\n",
        "            hc_up_gate_mix_supported(self.input_mix_weight_up.weight, self.hc_count)\n"
        "        )\n"
        "        self._use_sm75_hc_fused = (\n"
        '            os.environ.get("VLLM_SM75_HC_FUSED") == "1"\n'
        "            and not envs.VLLM_BATCH_INVARIANT\n"
        "            and config.hc_per_branch_norm\n"
        "        )\n"
        "\n"
        "    def _sm75_hc_fused_eligible(self, hidden_states: torch.Tensor) -> bool:\n"
        "        down = (\n"
        "            self.input_mix_weight_down_block_inject\n"
        "            if self.use_combine\n"
        "            else self.input_mix_weight_down\n"
        "        )\n"
        "        # LoRA wraps the modules after __init__; its delta must not be skipped.\n"
        "        return (\n"
        "            self._use_sm75_hc_fused\n"
        "            and 1 <= hidden_states.shape[0] <= HC_FUSED_MAX_M\n"
        "            and type(down) in (MergedColumnParallelLinear, ReplicatedLinear)\n"
        "            and type(self.input_mix_weight_up) is ReplicatedLinear\n"
        "        )\n"
        "\n"
        "    def _sm75_hc_fused(\n"
        "        self,\n"
        "        hidden_states: torch.Tensor,\n"
        "        prev_block_output: torch.Tensor | None,\n"
        "        prev_injection: torch.Tensor | None,\n"
        "    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:\n"
        "        down = (\n"
        "            self.input_mix_weight_down_block_inject\n"
        "            if self.use_combine\n"
        "            else self.input_mix_weight_down\n"
        "        )\n"
        "        return hc_fused_pre(\n"
        "            hidden_states,\n"
        "            prev_block_output,\n"
        "            prev_injection,\n"
        "            self.hc_norm.weight,\n"
        "            self.config.rms_norm_eps,\n"
        "            self.hc_count,\n"
        "            down.weight,\n"
        "            self.hc_lowrank,\n"
        "            self.input_mix_weight_up.weight,\n"
        "            self.use_combine,\n"
        "        )\n",
    ),
    (
        "        xn = grouped_gemma_rmsnorm(\n            hidden_states,\n",
        "        if self._sm75_hc_fused_eligible(hidden_states):\n"
        "            return self._sm75_hc_fused(hidden_states, None, None)\n"
        "        xn = grouped_gemma_rmsnorm(\n            hidden_states,\n",
    ),
    (
        "        hidden_states, xn = hc_combine_norm(\n",
        "        if self._sm75_hc_fused_eligible(hidden_states):\n"
        "            return self._sm75_hc_fused(\n"
        "                hidden_states, prev_block_output, prev_injection\n"
        "            )\n"
        "        hidden_states, xn = hc_combine_norm(\n",
    ),
]
for old, new in edits:
    assert text.count(old) == 1, f"{rel}: anchor not found once: {old!r}"
    text = text.replace(old, new)
path.write_text(text)
print(f"patched {rel}, installed ops/hc_fused.py")
