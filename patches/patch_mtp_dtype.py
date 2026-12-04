#!/usr/bin/env python3
"""MTP hyper-connection mixer in the serving dtype on Turing.

The fork builds the main model's hyper-connection weights in model_config.dtype on
SM75 (fp16, Turing has no bf16 GEMM), but the MTP head still hardcodes bfloat16, so
the first draft step fails with "expected mat1 and mat2 to have the same dtype".
"""

import sys
from pathlib import Path

site = Path(sys.argv[1])
rel = "vllm/models/qwen4_exp/nvidia/mtp.py"
path = site / rel
text = path.read_text()
edits = [
    (
        "            params_dtype=torch.bfloat16,\n",
        "            params_dtype=(\n"
        "                model_config.dtype\n"
        "                if current_platform.get_device_capability() == (7, 5)\n"
        "                else torch.bfloat16\n"
        "            ),\n",
    ),
    ("from vllm.sequence import IntermediateTensors\n",
     "from vllm.platforms import current_platform\nfrom vllm.sequence import IntermediateTensors\n"),
]
for old, new in edits:
    assert text.count(old) == 1, f"{rel}: anchor not found once: {old!r}"
    text = text.replace(old, new)
path.write_text(text)
print(f"patched {rel}")
