# vllm-qwen4-sm75

Serve **Qwen4-35B-A3B** on Turing GPUs (sm_75): 4x Tesla T10 16 GB or 2x RTX 2080 Ti 22 GB.

This is a thin layer of build-time patches on top of
[weicj/vLLM-2080Ti-Definitive](https://github.com/weicj/vLLM-2080Ti-Definitive) v0.3.1
(vLLM v0.34.0 for sm_75). All the heavy lifting for Turing — Marlin, FlashQLA, the QSA
kernels, CUDA graphs — comes from that fork and from upstream [vLLM](https://github.com/vllm-project/vllm).
What this repo adds:

| Patch | What it does | Switch |
|---|---|---|
| `patch_qwen4.py`, `serve/vllm_sm75_qwen4.py` | maps `qwen4_moe` to the fork's `Qwen4ExpForConditionalGeneration`, serves NVFP4 layers as W4A16 | always |
| `patch_pcie_custom_ar.py` | one-shot P2P custom all-reduce over PCIe for small messages (4x T10 has no NVLink) | `VLLM_SM75_PCIE_CUSTOM_AR_MAX_BYTES=524288` |
| `patch_mtp_dtype.py` | MTP head in fp16 on sm75 (was bf16, crashed with MTP on) | always |
| `nvfp4_gemv_sm75.cu`, `patch_nvfp4_gemv.py` | tensor-core NVFP4 GEMV (`mma.sync m16n8k8`) for ≤64 tokens instead of Marlin, which has no `cp.async` on Turing | `VLLM_SM75_NVFP4_GEMV=1` |
| `hc_fused.py`, `patch_hc_fused.py` | fused hyper-connection pre-pipeline for 1–4 token decode | `VLLM_SM75_HC_FUSED=1` |
| `patch_lm_head_nvfp4.py` | weight-only NVFP4 lm_head (248k vocab) | `VLLM_SM75_LM_HEAD_NVFP4=1` |
| `qsa_nvfp4_kv.py`, `patch_qsa_nvfp4_kv.py` | NVFP4 KV cache for the QSA layers: store kernel + sparse split-K attention with in-register E2M1/E4M3 decode | `--kv-cache-dtype=nvfp4` |
| `patch_qsa_sm75_splitk.py` | Turing split-K config for the QSA kernel past 24 query rows (MTP verify batches ran 8x slower) | always |
| `patch_dynsd_skip_sample.py` | sampling-free drafter graph for K=0 steps of dynamic speculative decoding | always |

How the NVFP4 kernels work on hardware without FP4/FP8: [`docs/nvfp4-sm75.html`](docs/nvfp4-sm75.html).

## Results

4x Tesla T10 (TP4, PCIe) and 2x RTX 2080 Ti 22 GB (TP2, NVLink). Checkpoint: routed experts **and** dense
projections NVFP4, n-gram table FP8 in pinned host RAM, KV cache NVFP4, all switches above on.
Decode is aggregate tok/s over N concurrent streams; prefill is tokens/s of one request.

| Config | KV tokens | Decode 1 / 2 / 4 / 8 / 16 streams | Prefill 8k / 32k | MTP acceptance |
|---|---|---|---|---|
| 4x T10, no MTP | 1.48M | 108 / 192 / 335 / 535 / 808 | 3423 / 2830 | — |
| 4x T10, MTP k=1 (default) | 1.20M | 141 / 227 / 414 / 591 / 783 | 3292 / 2716 | 73% |
| 2x 2080 Ti, no MTP | 1.39M | 132 / 225 / 397 / 639 / 993 | 3902 / 3295 | — |
| 2x 2080 Ti, MTP k=1 (default) | 1.01M | 183 / 279 / 455 / 612 / 998 | 3758 / 3093 | 70% |

Starting point (weicj image, experts-only NVFP4, fp8 KV, no MTP): 4x T10 89 / 488 / 751 tok/s and
2x 2080 Ti 103 / 604 / 982 tok/s at 1 / 8 / 16 streams. MTP k=1 is the default because single-stream
latency is what interactive use feels; for throughput-only serving remove the `--speculative-config`
line from `docker-compose.yml` to get ~20% more KV tokens.

Quality on fixed seeded subsets (greedy, thinking off): GSM8K 400 problems, MMLU 1000 questions,
key-value retrieval at 16k / 32k / 56k tokens (10 each). `tests/quality_eval.py`.

| Config (4x T10) | GSM8K | MMLU | Needle 16k / 32k / 56k |
|---|---|---|---|
| experts-only NVFP4, fp8 KV (reference) | 93.2% | 73.4% | 10 / 10 / 10 |
| + dense NVFP4, NVFP4 lm_head, NVFP4 KV, MTP k=1 | 94.2% | 74.2% | 10 / 10 / 10 |

Every per-change delta (dense, lm_head, KV) stayed within the ±2.5% confidence interval;
a second, independent NVFP4 quant of the experts differs from ours by the same amount.

## Build

```bash
# 1. the base image from weicj/vLLM-2080Ti-Definitive v0.3.1 (see its README) -> vllm-2080ti:0.3.1
# 2. this layer
docker build --build-arg BASE_IMAGE=vllm-2080ti:0.3.1 -t vllm-qwen4-sm75:latest .
```

## Checkpoint

There is no official Turing-friendly checkpoint; make one from the bf16 release
(`Qwen/Qwen4-35B-A3B`, revision `c06f0c19d9411aba77f8d5948f69ae825c7161cb`):

```bash
python3 tools/quantize_nvfp4.py --src Qwen4-35B-A3B --dst Qwen4-35B-A3B-NVFP4        # experts NVFP4, n-gram FP8
python3 tools/quantize_dense_nvfp4.py --src Qwen4-35B-A3B-NVFP4 --dst Qwen4-35B-A3B-NVFP4-dense   # + dense NVFP4
```

The result is 44 GB, of which 19 GB is the n-gram table that stays in host RAM; plan for
~40 GB of free RAM on the host.

## Run

```bash
cp .env.example .env   # set VLLM_MODELS_HOST to the directory that contains the checkpoint
docker compose up -d
curl -s localhost:8012/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"Hello"}]}'
```

Defaults in `docker-compose.yml`: TP4, 64k context, 16 sequences, NVFP4 KV, MTP k=1 with CUDA
graphs up to 32 tokens (`max-num-seqs x (k+1)`). For 2x 2080 Ti with NVLink set `VLLM_TP=2`,
`VLLM_GPUS=0,1` and leave `VLLM_SM75_PCIE_CUSTOM_AR_MAX_BYTES=0`.

## Tests and tools

- `tests/test_nvfp4_gemv.py`, `tests/test_nvfp4_kv.py`: kernels vs fp16 reference (run in the image on a GPU).
- `tests/bench.py`: decode/prefill benchmark; `tests/quality_eval.py`, `tests/quality_ab.py`: quality.
- `bench/`: launcher (`run.sh`), profiler step breakdown, kernel microbenchmarks.

## Credits

- [weicj/vLLM-2080Ti-Definitive](https://github.com/weicj/vLLM-2080Ti-Definitive) — the sm_75 vLLM this builds on.
- [vLLM](https://github.com/vllm-project/vllm) — Apache-2.0.
- [Qwen](https://huggingface.co/Qwen) — Qwen4-35B-A3B.

Apache-2.0.
