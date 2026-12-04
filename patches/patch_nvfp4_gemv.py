#!/usr/bin/env python3
"""Opt-in tensor-core NVFP4 linear for Turing decode (VLLM_SM75_NVFP4_GEMV=1).

MarlinNvFp4LinearKernel takes 9-22 us per dense linear at 1..16 tokens on SM75 even
for sub-MB weights (1.7-1.8 ms of a TP4 decode step). nvfp4_gemv.py keeps the
checkpoint bytes, only reordered for mma.sync fragments (no Marlin copy, same
memory), and serves every batch size: tensor-core GEMV up to 64 tokens, fp16
dequant + cuBLAS above. Layers the kernel cannot take (N % 16, K % 64, non-fp16
bias) stay on Marlin. The extension is compiled here for sm_75 (nvcc, no GPU).
"""

import shutil
import sys
from pathlib import Path

site = Path(sys.argv[1])
pkg = site / "vllm/model_executor/kernels/linear/nvfp4"
here = Path(__file__).parent
shutil.copyfile(here / "nvfp4_gemv.py", pkg / "sm75_gemv.py")
shutil.copyfile(here / "nvfp4_gemv_sm75.cu", pkg / "nvfp4_gemv_sm75.cu")

rel = "vllm/model_executor/kernels/linear/nvfp4/marlin.py"
path = site / rel
text = path.read_text()
edits = [
    (
        "from .base import NvFp4LinearKernel, NvFp4LinearLayerConfig\n",
        "from . import sm75_gemv\n"
        "from .base import NvFp4LinearKernel, NvFp4LinearLayerConfig\n",
    ),
    (
        "    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:\n"
        "        logger.warning_once(\n",
        "    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:\n"
        "        if sm75_gemv.enabled() and sm75_gemv.prepare_layer(layer):\n"
        '            logger.info_once("Using SM75 tensor-core NVFP4 GEMV instead of Marlin")\n'
        "            return\n"
        "        logger.warning_once(\n",
    ),
    (
        "        return apply_fp4_marlin_linear(\n",
        '        if hasattr(layer, "sm75_nvfp4_cfg"):\n'
        "            return sm75_gemv.apply(layer, x, bias)\n"
        "        return apply_fp4_marlin_linear(\n",
    ),
]
for old, new in edits:
    assert text.count(old) == 1, f"{rel}: anchor not found once: {old!r}"
    text = text.replace(old, new)
path.write_text(text)

sys.path.insert(0, str(pkg))
import sm75_gemv  # noqa: E402

so = sm75_gemv.build(pkg)
print(f"patched {rel}, installed sm75_gemv.py, built {so.name}")
