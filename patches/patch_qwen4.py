#!/usr/bin/env python3
"""Anchored edits that let the SM75 fork (vLLM 0.34.0) load Qwen4 MoE checkpoints.

Qwen4-35B-A3B (`qwen4_moe`) has the same modules and weight names as Qwen4Exp
(Qwen3.8-Flash-Next), which the fork already serves on sm_75; only sizes differ.
Upstream adds `Qwen4MoeForConditionalGeneration` as an alias of the Qwen4Exp class
(vllm-project/vllm#71659). Here the config is normalised to Qwen4Exp once, at load
time, so every check keyed on the Qwen4Exp architecture name (engram pool, DCP,
speculative MTP, the fork's PLE codebook sharding) applies unchanged.

Every anchor is asserted: a fork bump that moves the code fails the image build.
"""

import sys
from pathlib import Path

site = Path(sys.argv[1])


def edit(rel, old, new, count=1):
    path = site / rel
    text = path.read_text()
    found = text.count(old)
    assert found == count, f"{rel}: anchor found {found} times, expected {count}:\n{old}"
    path.write_text(text.replace(old, new))
    print(f"patched {rel}")


edit(
    "vllm/transformers_utils/config.py",
    '        elif model_type == "qwen3_asr" and "thinker_config" in config_dict:\n',
    '        elif model_type == "qwen4_moe":\n'
    "            from transformers import Qwen4ExpConfig\n"
    "\n"
    "            # Qwen4 MoE is Qwen4Exp with other sizes (vllm-project/vllm#71659).\n"
    "            for section in (\"text\", \"vision\"):\n"
    "                if f\"{section}_config\" in config_dict:\n"
    "                    config_dict[f\"{section}_config\"][\"model_type\"] = (\n"
    "                        f\"qwen4_exp_{section}\"\n"
    "                    )\n"
    '            config_dict["model_type"] = "qwen4_exp"\n'
    '            config_dict["architectures"] = ["Qwen4ExpForConditionalGeneration"]\n'
    '            kwargs.setdefault("name_or_path", str(model))\n'
    "            config = Qwen4ExpConfig.from_dict(config_dict, **kwargs)\n"
    '        elif model_type == "qwen3_asr" and "thinker_config" in config_dict:\n',
)
