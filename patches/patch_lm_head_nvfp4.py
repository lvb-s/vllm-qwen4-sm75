#!/usr/bin/env python3
"""Opt-in weight-only NVFP4 lm_head (VLLM_SM75_LM_HEAD_NVFP4=1).

The fp16 lm_head (248320 x 2048) is read every decode step: about 1 ms of a ~11 ms
step on 4x Tesla T10. The fork already quantizes a copy of the target lm_head for
drafters (`quantized_lm_head_copy`, W4A16 kernel); this applies it to the model's own
unquantized ParallelLMHead after the other weights are processed, and the fp16
weight is released with the original module.
"""

import sys
from pathlib import Path

site = Path(sys.argv[1])
rel = "vllm/model_executor/model_loader/utils.py"
path = site / rel
text = path.read_text()
old = "    finalize_model_weights(model, target_device)\n"
new = (
    '    if os.environ.get("VLLM_SM75_LM_HEAD_NVFP4") == "1":\n'
    "        _quantize_lm_heads_nvfp4(model)\n"
    + old
)
helper = '''

def _quantize_lm_heads_nvfp4(model: nn.Module) -> None:
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.quantization.online.lm_head import (
        quantized_lm_head_copy,
    )
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    heads = [
        parent
        for parent in model.modules()
        if type(getattr(parent, "lm_head", None)) is ParallelLMHead
        and isinstance(parent.lm_head.quant_method, UnquantizedLinearMethod)
    ]
    for parent in heads:
        parent.lm_head = quantized_lm_head_copy(parent.lm_head, "nvfp4")
    torch.cuda.empty_cache()


@contextmanager
def device_loading_context('''
anchor = "\n\n@contextmanager\ndef device_loading_context("
for a in (old, anchor, "\nimport inspect\n"):
    assert text.count(a) == 1, f"{rel}: anchor not found once: {a!r}"
text = text.replace(old, new).replace(anchor, helper).replace("\nimport inspect\n", "\nimport inspect\nimport os\n")
path.write_text(text)
print(f"patched {rel}")
