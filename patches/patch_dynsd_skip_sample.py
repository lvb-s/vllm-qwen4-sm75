#!/usr/bin/env python3
"""Dynamic SD: K=0 steps replay a draft-prefill graph without sampling.

With `num_speculative_tokens_per_batch_size`, a step that schedules K=0 still runs
the MTP draft prefill to keep the drafter KV cache in sync. The eager path skips
sampling (`skip_sample`), but FULL graph replay used the graph captured with the
lm_head, logits all-gather and sampler, so every K=0 step paid ~1 ms of logits
work on TP2 (2x vocab GEMM + all-gather + top-k/top-p) for drafts it then threw
away. Capture a sampling-free twin of every FULL draft-prefill graph and replay it
when K=0.
"""

import sys
from pathlib import Path

site = Path(sys.argv[1])
spec = "vllm/v1/worker/gpu/spec_decode"
files = {
    f"{spec}/autoregressive/cudagraph_utils.py": [
        (
            "    def capture(\n        self,\n        forward_fn: Callable,\n",
            "    def skip_sample_desc(\n"
            "        self, desc: BatchExecutionDescriptor\n"
            "    ) -> BatchExecutionDescriptor:\n"
            '        """The sampling-free twin of a FULL draft-prefill graph, if captured."""\n'
            "        if desc.cg_mode != CUDAGraphMode.FULL:\n"
            "            return desc\n"
            "        skip = SpeculatorBatchDescriptor(**vars(desc), num_speculative_tokens=0)\n"
            "        return skip if skip in self.graphs else desc\n"
            "\n"
            "    def capture(\n        self,\n        forward_fn: Callable,\n",
        ),
        (
            "        specialize_spec_tokens: bool = False,\n"
            "        slot_mappings_buffer: torch.Tensor | None = None,\n"
            "    ) -> None:\n",
            "        specialize_spec_tokens: bool = False,\n"
            "        slot_mappings_buffer: torch.Tensor | None = None,\n"
            "        skip_sample_variants: bool = False,\n"
            "    ) -> None:\n",
        ),
        (
            "\n        def create_forward_fn(\n",
            "\n        if skip_sample_variants:\n"
            "            full_descs = self._capture_descs.get(CUDAGraphMode.FULL, [])\n"
            "            self._capture_descs[CUDAGraphMode.FULL] = full_descs + [\n"
            "                SpeculatorBatchDescriptor(**vars(desc), num_speculative_tokens=0)\n"
            "                for desc in full_descs\n"
            "            ]\n"
            "\n        def create_forward_fn(\n",
        ),
        (
            "                    else self.vllm_config.num_speculative_tokens\n"
            "                )\n"
            "            return lambda cg_mode: forward_fn(\n",
            "                    else self.vllm_config.num_speculative_tokens\n"
            "                )\n"
            "            elif (\n"
            "                isinstance(desc, SpeculatorBatchDescriptor)\n"
            "                and desc.num_speculative_tokens == 0\n"
            "            ):\n"
            '                forward_kwargs["skip_sample"] = True\n'
            "            return lambda cg_mode: forward_fn(\n",
        ),
    ],
    f"{spec}/autoregressive/speculator.py": [
        (
            "    @property\n    def advance_draft_positions(self) -> bool:\n",
            "    @property\n"
            "    def prefill_skip_sample_graphs(self) -> bool:\n"
            '        """Capture draft-prefill graphs that skip sampling, for K=0 steps."""\n'
            "        return False\n"
            "\n"
            "    @property\n    def advance_draft_positions(self) -> bool:\n",
        ),
        (
            '            progress_bar_desc="Capturing prefill CUDA graphs",\n'
            "            slot_mappings_buffer=self._prefill_capture_slot_mappings(),\n"
            "        )\n",
            '            progress_bar_desc="Capturing prefill CUDA graphs",\n'
            "            slot_mappings_buffer=self._prefill_capture_slot_mappings(),\n"
            "            skip_sample_variants=self.prefill_skip_sample_graphs,\n"
            "        )\n",
        ),
    ],
    f"{spec}/target_dependent_ar/speculator.py": [
        (
            "    @torch.inference_mode()\n    def propose(\n",
            "    @property\n"
            "    def prefill_skip_sample_graphs(self) -> bool:\n"
            "        # Only dynamic SD schedules K=0 while still running the draft prefill.\n"
            "        return self.speculative_config.uses_dynamic_speculative_decoding()\n"
            "\n"
            "    @torch.inference_mode()\n    def propose(\n",
        ),
        (
            "            assert self.prefill_cudagraph_manager is not None\n"
            "            self.prefill_cudagraph_manager.run_fullgraph(prefill_batch_desc)\n",
            "            assert self.prefill_cudagraph_manager is not None\n"
            "            if num_speculative_tokens == 0:\n"
            "                prefill_batch_desc = (\n"
            "                    self.prefill_cudagraph_manager.skip_sample_desc(\n"
            "                        prefill_batch_desc\n"
            "                    )\n"
            "                )\n"
            "            self.prefill_cudagraph_manager.run_fullgraph(prefill_batch_desc)\n",
        ),
    ],
}
for rel, edits in files.items():
    path = site / rel
    text = path.read_text()
    for old, new in edits:
        assert text.count(old) == 1, f"{rel}: anchor not found once: {old!r}"
        text = text.replace(old, new)
    path.write_text(text)
    print(f"patched {rel}")
