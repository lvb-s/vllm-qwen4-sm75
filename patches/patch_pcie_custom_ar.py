#!/usr/bin/env python3
"""Opt-in custom all-reduce for more than two PCIe GPUs with working P2P.

vLLM turns the custom all-reduce off for >2 GPUs without NVLink, so on 4x Tesla T10
every decode all-reduce (81 per token for Qwen4-35B-A3B) goes through the NCCL ring:
74 us each at batch 1, 138 us at batch 16, about 70% of a decode step. Decode
messages are small (hidden 2048 x fp16 x batch), where the one-shot P2P kernel wins.

With VLLM_SM75_PCIE_CUSTOM_AR_MAX_BYTES=<n> the group is treated as fully connected
for messages up to n bytes; larger ones (long prefill chunks) stay on NCCL. The P2P
self-test that follows still disables the kernel when P2P does not work.
"""

import sys
from pathlib import Path

site = Path(sys.argv[1])
rel = "vllm/distributed/device_communicators/custom_all_reduce.py"
path = site / rel
text = path.read_text()
old = "        if same_node and world_size > 2 and not fully_connected:\n"
new = (
    '        pcie_max = int(os.environ.get("VLLM_SM75_PCIE_CUSTOM_AR_MAX_BYTES", "0"))\n'
    "        if same_node and world_size > 2 and not fully_connected and pcie_max > 0:\n"
    "            fully_connected = True\n"
    "            max_size = min(max_size, pcie_max)\n"
    "            logger.info(\"Custom allreduce over PCIe P2P for messages up to %d bytes\", max_size)\n"
    + old
)
assert text.count(old) == 1, f"{rel}: anchor not found once"
assert text.count("\nimport torch\n") == 1, f"{rel}: import anchor not found once"
text = text.replace(old, new).replace("\nimport torch\n", "\nimport os\n\nimport torch\n")
path.write_text(text)
print(f"patched {rel}")
