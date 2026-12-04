#!/usr/bin/env python3
"""QSA sparse split-K config for Turing past 24 query rows.

The default `_select_config` table (tuned on GB300) drops to one warp and 4-16
splits once num_rows * num_kv_heads exceeds 24. On TP2 (one KV head per rank)
that is every MTP verify batch above 24 tokens (K=1 at 13+ streams, K=2 at 9+),
where `_qsa_sparse_paged_gqa_splitk_kernel` ran 615 us per layer instead of
~70 us: 6.1 ms of a 31 ms step at 16 streams x 2 tokens. N16 / 2 warps / 16
splits measured 4-6x faster on an RTX 2080 Ti for 32-256 rows (fp8 cache,
selection width 2048) with outputs matching the reference config.
"""

import sys
from pathlib import Path

site = Path(sys.argv[1])
rel = "vllm/models/qwen4_exp/nvidia/ops/qsa.py"
path = site / rel
text = path.read_text()
edits = [
    (
        "        # Head dimension 256 with N64 needs more than 64 KiB per CTA on Turing.\n"
        "        BLOCK_N = 32\n",
        "        # Head dimension 256 with N64 needs more than 64 KiB per CTA on Turing.\n"
        "        BLOCK_N = 32\n"
        "        if 24 < base_programs <= 2048:\n"
        "            # One warp with few splits is 4-6x slower here on Turing.\n"
        "            BLOCK_N, target_splits, num_warps = 16, 16, 2\n",
    ),
]
for old, new in edits:
    assert text.count(old) == 1, f"{rel}: anchor not found once: {old!r}"
    text = text.replace(old, new)
path.write_text(text)
print(f"patched {rel}")
