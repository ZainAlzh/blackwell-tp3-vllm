#!/usr/bin/env bash
# GLM-5.3-Flash-NVFP4 · TP3 pad · SM120 NoPE · land launcher
# Land: Marlin + MTP-5 + bf16 KV + TRITON_MLA_SPARSE + thinking high
# Never mutates the checkpoint tree. Serve from local NVMe only.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_PATH="${MODEL_PATH:-${ROOT}/weights}"
PADDED_CONFIG="${PADDED_CONFIG:-${ROOT}/overlay-tp3/config.padded.json}"
TEMPLATE="${TEMPLATE:-${MODEL_PATH}/chat_template.jinja}"
IMAGE="${IMAGE:-vllm/vllm-openai:glm53-flash-x86_64-cu130@sha256:2e771fa615452282cc331eb418b3ef21636fce355bea0491fca89e6d362ab703}"
NAME="${NAME:-glm53-tp3}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8001}"
SITE=/usr/local/lib/python3.12/dist-packages/vllm
SM120="${ROOT}/overlay-sm120"
OVERLAY="${ROOT}/overlay-tp3"

HF_OVERRIDES='{"num_attention_heads":66,"num_key_value_heads":66,"linear_num_heads":66,"moe_intermediate_size":2112,"text_config":{"num_attention_heads":66,"num_key_value_heads":66,"linear_num_heads":66,"moe_intermediate_size":2112,"linear_attn_config":{"num_heads":66}}}'

usage() {
  cat <<'EOF'
Usage: bin/serve.sh [--check | --check-overlays | --pre | --help]

  (no flags)        Verify weights, overlays, and image, then launch vLLM in Docker
  --check           Verify local NVMe weights, config, overlays, and Docker image
  --check-overlays  Verify padded config and SM120/TP3 overlay invariants only (CPU-only)
  --pre             Remove exited/dead/created containers matching NAME
  -h, --help        Show this help message
EOF
}

pre_rm_exited() {
  local st cid
  for st in exited dead created; do
    while IFS= read -r cid; do
      [ -n "$cid" ] || continue
      echo "removing ${st} ${NAME} (${cid})"
      docker rm "$cid" || echo "warn: docker rm ${st} ${cid} already gone"
    done < <(docker ps -aq -f "name=^/${NAME}$" -f "status=${st}" || true)
  done
}

assert_local_disk() {
  local path="$1"
  if command -v findmnt >/dev/null 2>&1; then
    local src fstype
    src=$(findmnt -n -o SOURCE --target "$path" 2>/dev/null || true)
    fstype=$(findmnt -n -o FSTYPE --target "$path" 2>/dev/null || true)
    case "$fstype" in
      nfs|nfs4|cifs|smbfs)
        echo "FATAL $path is on $fstype ($src). Copy weights to local NVMe first." >&2
        exit 3
        ;;
    esac
  fi
}

check_overlays() {
  test -f "$PADDED_CONFIG" || { echo "FATAL missing padded config $PADDED_CONFIG" >&2; exit 3; }
  for f in \
    "$SM120/models/glm5next/nvidia/model.py" \
    "$SM120/models/glm5next/nvidia/mtp.py" \
    "$SM120/v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py" \
    "$SM120/v1/attention/backends/mla/flashinfer_mla_sparse.py" \
    "$SM120/platforms/cuda.py" \
    "$SM120/v1/attention/backends/registry.py" \
    "$SM120/v1/attention/backends/mla/triton_mla_sparse.py" \
    "$SM120/v1/attention/ops/triton_mla_sparse_kernel.py" \
    "$SM120/model_executor/layers/sparse_attn_indexer_kpool.py" \
    "$SM120/model_executor/layers/fused_moe/experts/flashinfer_b12x_moe.py" \
    "$SM120/model_executor/layers/fused_moe/oracle/nvfp4.py" \
    "$OVERLAY/model_executor/layers/vocab_parallel_embedding.py" \
    "$OVERLAY/model_executor/model_loader/weight_utils.py" \
    "$OVERLAY/model_executor/parameter.py"
  do
    test -f "$f" || { echo "FATAL missing overlay $f" >&2; exit 3; }
  done

  python3 - "$PADDED_CONFIG" "$SM120" <<'PY'
import json, sys
from pathlib import Path

padded_path, sm120_root = Path(sys.argv[1]), Path(sys.argv[2])
with padded_path.open("r", encoding="utf-8") as fh:
    pad = json.load(fh)
pt = pad["text_config"]
if (pt["num_attention_heads"], pt["moe_intermediate_size"]) != (66, 2112):
    print("FATAL padded config expected 66/2112", file=sys.stderr)
    sys.exit(3)
if pad.get("vocab_size", 154880) != 154880 or pt.get("vocab_size", 154880) != 154880:
    print("FATAL vocab_size must stay 154880", file=sys.stderr)
    sys.exit(3)

sm120 = (sm120_root / "v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py").read_text(encoding="utf-8")
if "self.rope_pad = 64" not in sm120 or "supports_dense_mha_prefill = False" not in sm120:
    print("FATAL SM120 NoPE overlay missing rope_pad", file=sys.stderr)
    sys.exit(3)
model = (sm120_root / "models/glm5next/nvidia/model.py").read_text(encoding="utf-8")
if "TP=3: 64 heads" not in model or "buffer_width = topk_tokens\n" not in model:
    print("FATAL merged model.py missing TP3 or NoPE buffer_width", file=sys.stderr)
    sys.exit(3)
kpool = (sm120_root / "model_executor/layers/sparse_attn_indexer_kpool.py").read_text(encoding="utf-8")
if kpool.count("pool_ids[:, : select_k - 1]") != 2:
    print("FATAL kpool overlay missing select_k-1 trim", file=sys.stderr)
    sys.exit(3)
b12x = (sm120_root / "model_executor/layers/fused_moe/experts/flashinfer_b12x_moe.py").read_text(encoding="utf-8")
if "swiglu_limit=self.swiglu_limit" not in b12x or "swigluoai_uninterleave" not in b12x:
    print("FATAL b12x overlay missing swiglu_limit wiring", file=sys.stderr)
    sys.exit(3)
nv = (sm120_root / "model_executor/layers/fused_moe/oracle/nvfp4.py").read_text(encoding="utf-8")
clamp = nv[nv.index("NVFP4_BACKENDS_WITH_CLAMP"):nv.index("}", nv.index("NVFP4_BACKENDS_WITH_CLAMP"))]
if "FLASHINFER_B12X" not in clamp:
    print("FATAL nvfp4 overlay missing FLASHINFER_B12X clamp", file=sys.stderr)
    sys.exit(3)
print("SM120_OK rope_pad + buffer_width + kpool trim")
print("B12X_OK swiglu_limit + clamp allowlist")
PY
}

check() {
  check_overlays
  assert_local_disk "$MODEL_PATH"
  test -f "$MODEL_PATH/config.json" || { echo "FATAL missing stock config $MODEL_PATH/config.json" >&2; exit 3; }
  test -f "$TEMPLATE" || { echo "FATAL missing chat template $TEMPLATE" >&2; exit 3; }
  shards=$(find "$MODEL_PATH" -maxdepth 1 -name "model-*-of-00120.safetensors" | wc -l | tr -d '[:space:]')
  (( shards == 120 )) || { echo "FATAL expected 120 shards, got $shards" >&2; exit 3; }
  python3 - "$MODEL_PATH/config.json" <<'PY'
import json, sys
from pathlib import Path

stock_path = Path(sys.argv[1])
with stock_path.open("r", encoding="utf-8") as fh:
    stock = json.load(fh)
st = stock["text_config"]
if (st["num_attention_heads"], st["moe_intermediate_size"]) != (64, 2048):
    print("FATAL stock config.json was mutated; expected 64/2048", file=sys.stderr)
    sys.exit(3)
print("PAD_OK stock=64/2048 padded=66/2112 vocab=154880")
PY
  docker image inspect "$IMAGE" >/dev/null
  echo "CHECK_OK image=$IMAGE"
}

if [ "$#" -gt 1 ]; then
  echo "FATAL unexpected arguments: $*" >&2
  usage >&2
  exit 2
fi

case "${1:-}" in
  "")
    ;;
  -h|--help)
    usage
    exit 0
    ;;
  --pre)
    pre_rm_exited
    exit 0
    ;;
  --check-overlays)
    check_overlays
    exit 0
    ;;
  --check)
    check
    exit 0
    ;;
  *)
    echo "FATAL unknown option: $1" >&2
    usage >&2
    exit 2
    ;;
esac

check

if docker ps --format "{{.Names}}" | grep -qx "$NAME"; then
  echo "adopting running $NAME"
  exec docker wait "$NAME"
fi

pre_rm_exited

REASONING_PARSER="${REASONING_PARSER:-glm45}"
ENFORCE_EAGER="${ENFORCE_EAGER:-0}"
MTP_TOKENS="${MTP_TOKENS:-5}"
SPEC_METHOD="${SPEC_METHOD:-mtp}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-bfloat16}"
ATTENTION_BACKEND="${ATTENTION_BACKEND:-TRITON_MLA_SPARSE}"
THINKING_DEFAULT="${THINKING_DEFAULT:-true}"
REASONING_EFFORT="${REASONING_EFFORT:-high}"
MOE_BACKEND="${MOE_BACKEND:-marlin}"
DOCKER_PRIVILEGED="${DOCKER_PRIVILEGED:-1}"

case "$THINKING_DEFAULT" in
  true|false) ;;
  *) echo "FATAL THINKING_DEFAULT must be true or false (got $THINKING_DEFAULT)" >&2; exit 2 ;;
esac
if ! [[ "$MTP_TOKENS" =~ ^(0|[1-9][0-9]*)$ ]]; then
  echo "FATAL MTP_TOKENS must be a non-negative integer without leading zeros (got $MTP_TOKENS)" >&2
  exit 2
fi
if ! [[ "$SPEC_METHOD" =~ ^[a-zA-Z0-9_-]+$ ]]; then
  echo "FATAL SPEC_METHOD contains invalid characters (got $SPEC_METHOD)" >&2
  exit 2
fi
if ! [[ "$REASONING_EFFORT" =~ ^[a-zA-Z0-9_-]+$ ]]; then
  echo "FATAL REASONING_EFFORT contains invalid characters (got $REASONING_EFFORT)" >&2
  exit 2
fi

EAGER_ARGS=()
if [ "$ENFORCE_EAGER" = "1" ]; then
  EAGER_ARGS+=(--enforce-eager)
fi
SPEC_ARGS=()
if [ "$MTP_TOKENS" != "0" ]; then
  SPEC_JSON=$(printf '{"method":"%s","num_speculative_tokens":%s}' "$SPEC_METHOD" "$MTP_TOKENS")
  SPEC_ARGS+=(--speculative-config "$SPEC_JSON")
fi
ATTN_ARGS=()
if [ -n "$ATTENTION_BACKEND" ]; then
  ATTN_ARGS+=(--attention-backend "$ATTENTION_BACKEND")
fi
PRIV_ARGS=()
if [ "$DOCKER_PRIVILEGED" = "1" ]; then
  # Needed on some Blackwell hosts for NVML / peer-to-peer GPU access inside Docker.
  PRIV_ARGS+=(--privileged)
fi
echo "LAND reasoning=$REASONING_PARSER eager=$ENFORCE_EAGER spec=$SPEC_METHOD mtp=$MTP_TOKENS kv=$KV_CACHE_DTYPE attn=$ATTENTION_BACKEND think=$THINKING_DEFAULT effort=$REASONING_EFFORT moe=$MOE_BACKEND"

# Do not pass --block-size 128 (kpool 288 fails DeepGEMM).
exec docker run --rm --name "$NAME" \
  --gpus all --ipc=host ${PRIV_ARGS[@]+"${PRIV_ARGS[@]}"} \
  -p "${HOST}:${PORT}:8001" \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
  -e OMP_NUM_THREADS=1 \
  -e HF_HUB_OFFLINE=1 \
  -e TRANSFORMERS_OFFLINE=1 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e TORCH_CUDA_ARCH_LIST=12.0a \
  -e FLASHINFER_CUDA_ARCH_LIST=12.0a \
  -e FLASHINFER_DISABLE_VERSION_CHECK=1 \
  -v "$MODEL_PATH:/model:ro" \
  -v "$PADDED_CONFIG:/model/config.json:ro" \
  -v "$TEMPLATE:/templates/chat_template.jinja:ro" \
  -v "$SM120/models/glm5next/nvidia/model.py:${SITE}/models/glm5next/nvidia/model.py:ro" \
  -v "$SM120/models/glm5next/nvidia/mtp.py:${SITE}/models/glm5next/nvidia/mtp.py:ro" \
  -v "$SM120/v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py:${SITE}/v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py:ro" \
  -v "$SM120/v1/attention/backends/mla/flashinfer_mla_sparse.py:${SITE}/v1/attention/backends/mla/flashinfer_mla_sparse.py:ro" \
  -v "$SM120/platforms/cuda.py:${SITE}/platforms/cuda.py:ro" \
  -v "$SM120/v1/attention/backends/registry.py:${SITE}/v1/attention/backends/registry.py:ro" \
  -v "$SM120/v1/attention/backends/mla/triton_mla_sparse.py:${SITE}/v1/attention/backends/mla/triton_mla_sparse.py:ro" \
  -v "$SM120/v1/attention/ops/triton_mla_sparse_kernel.py:${SITE}/v1/attention/ops/triton_mla_sparse_kernel.py:ro" \
  -v "$SM120/model_executor/layers/sparse_attn_indexer_kpool.py:${SITE}/model_executor/layers/sparse_attn_indexer_kpool.py:ro" \
  -v "$SM120/model_executor/layers/fused_moe/experts/flashinfer_b12x_moe.py:${SITE}/model_executor/layers/fused_moe/experts/flashinfer_b12x_moe.py:ro" \
  -v "$SM120/model_executor/layers/fused_moe/oracle/nvfp4.py:${SITE}/model_executor/layers/fused_moe/oracle/nvfp4.py:ro" \
  -v "$OVERLAY/model_executor/layers/vocab_parallel_embedding.py:${SITE}/model_executor/layers/vocab_parallel_embedding.py:ro" \
  -v "$OVERLAY/model_executor/model_loader/weight_utils.py:${SITE}/model_executor/model_loader/weight_utils.py:ro" \
  -v "$OVERLAY/model_executor/parameter.py:${SITE}/model_executor/parameter.py:ro" \
  "$IMAGE" \
  /model \
  --host 0.0.0.0 \
  --port 8001 \
  --trust-remote-code \
  --tensor-parallel-size 3 \
  --pipeline-parallel-size 1 \
  --gpu-memory-utilization 0.90 \
  --max-model-len 262144 \
  --max-num-seqs 2 \
  --max-num-batched-tokens 8192 \
  --moe-backend "$MOE_BACKEND" \
  --kv-cache-dtype "$KV_CACHE_DTYPE" \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --no-enable-flashinfer-autotune \
  --mm-encoder-tp-mode data \
  --hf-overrides "$HF_OVERRIDES" \
  --enable-auto-tool-choice \
  --tool-call-parser glm47 \
  --reasoning-parser "$REASONING_PARSER" \
  --chat-template /templates/chat_template.jinja \
  --default-chat-template-kwargs "{\"enable_thinking\":${THINKING_DEFAULT},\"reasoning_effort\":\"${REASONING_EFFORT}\"}" \
  --served-model-name glm-5.3-flash glm-5.3-flash-nvfp4 \
  ${EAGER_ARGS[@]+"${EAGER_ARGS[@]}"} \
  ${SPEC_ARGS[@]+"${SPEC_ARGS[@]}"} \
  ${ATTN_ARGS[@]+"${ATTN_ARGS[@]}"}
