#!/usr/bin/env bash
# Experiment launcher: same flags as docker-compose.yml, extra vLLM args appended.
#   GPUS=0,1,2,3 TP=4 MODELS=/srv/mlmodels/qwen4-35b-a3b-nvfp4-vllm bench/run.sh [extra vllm args...]
set -euo pipefail
: "${MODELS:?host dir that contains Qwen4-35B-A3B-NVFP4}"
IMAGE=${IMAGE:-vllm-qwen4-sm75:latest}
NAME=${NAME:-qwen4-exp}
GPUS=${GPUS:-0,1,2,3}
TP=${TP:-4}
PORT=${PORT:-8012}
SEQS=${SEQS:-16}
AR=${AR---disable-custom-all-reduce}  # AR= enables the P2P custom all-reduce
CACHE=${CACHE:-$HOME/vllm-test/qwen4-exp}
DEFAULT_ENGRAM='{"cpu_offload":true,"disk_offload":false}'
DEFAULT_COMPILE="{\"mode\":0,\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"max_cudagraph_capture_size\":$SEQS}"
ENGRAM=${ENGRAM:-$DEFAULT_ENGRAM}
COMPILE=${COMPILE:-$DEFAULT_COMPILE}
mkdir -p "$CACHE/triton" "$CACHE/hf"
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" --runtime nvidia --ipc host --network host \
  -e NVIDIA_VISIBLE_DEVICES="$GPUS" -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
  -e HF_HUB_OFFLINE=1 -e VLLM_KV_CACHE_LAYOUT=BLNHC ${ENVS:-} \
  -v "$MODELS":/models:ro -v "$CACHE/triton":/root/.triton -v "$CACHE/hf":/root/.cache \
  "$IMAGE" \
  --model=/models/${MODEL_DIR:-Qwen4-35B-A3B-NVFP4} --served-model-name=Qwen4-35B-A3B \
  --host=0.0.0.0 --port="$PORT" --tensor-parallel-size="$TP" \
  --dtype=half --quantization=modelopt_mixed --moe-backend=marlin --kv-cache-dtype=fp8 \
  $AR --max-model-len="${LEN:-65536}" --max-num-seqs="$SEQS" \
  --max-num-batched-tokens="${BATCHED:-4096}" --gpu-memory-utilization="${UTIL:-0.92}" \
  --enable-chunked-prefill --no-enable-prefix-caching --reasoning-parser=qwen3 \
  --mm-processor-cache-gb=0 '--limit-mm-per-prompt={"image": 1, "video": 0}' \
  "--engram-config=$ENGRAM" \
  '--additional-config={"gdn_prefill_backend":"flashqla_legacy"}' \
  "--compilation-config=$COMPILE" \
  "$@"
for _ in $(seq 120); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && { echo ready; exit 0; }
  docker inspect -f '{{.State.Running}}' "$NAME" | grep -q true || { docker logs --tail 40 "$NAME"; exit 1; }
  sleep 10
done
echo timeout; exit 1
