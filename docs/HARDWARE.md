# Hardware and fit

## This deploy

| | |
|---|---|
| GPUs | 3× RTX PRO 6000 Blackwell, 96 GB each |
| Parallel | Tensor-parallel 3, pipeline-parallel 1 |
| Weights | [LibertAIDAI/GLM-5.3-Flash-NVFP4](https://huggingface.co/LibertAIDAI/GLM-5.3-Flash-NVFP4) on **local NVMe** (~182 GiB, 120 shards) |
| Quant | Routed experts NVFP4 (ModelOpt). KDA / MLA / vision / MTP / embeddings stay BF16. |
| Image | `vllm/vllm-openai:glm53-flash-x86_64-cu130@sha256:2e771fa615452282cc331eb418b3ef21636fce355bea0491fca89e6d362ab703` |
| Arch env | `TORCH_CUDA_ARCH_LIST=12.0a` · `FLASHINFER_CUDA_ARCH_LIST=12.0a` |

Official `zai-org/GLM-5.3-Flash` FP8 (~306 GiB) does not fit 3×96 GB.

## Why a pad exists

Stock GLM-5.3-Flash: **64** attention heads, **2048** MoE intermediate. Neither divides by 3. vLLM refuses TP3 at init.

Land pad (runtime bind-mount + `hf_overrides`, **checkpoint tree untouched**):

| Dim | Stock | Padded | ÷3 |
|---|---:|---:|---:|
| `num_attention_heads` / KV / linear heads | 64 | **66** | 22 |
| `moe_intermediate_size` | 2048 | **2112** | 704 |
| `vocab_size` | 154880 | **154880** | unpadded |

Dummy channels only. Do **not** pad vocab. Do **not** use 2304 MoE (that was a FlashInfer-B12X-only experiment).

Precedent: GLM-5.2 TP3 used MoE 2048→2112 the same way.

## Memory (land)

| | |
|---|---|
| Weights | ~63.8 GiB / rank |
| GPU util | 0.90 |
| KV | `bfloat16` · **1,178,872** tokens |
| Context | `--max-model-len 262144` |
| Seats | `--max-num-seqs 2` (KDA state, not KV, is the seat cap) |
| Batched tokens | 8192 |

Do not pass `--block-size 128` (kpool 288 fails DeepGEMM).

## Local disk only

Serve only from local NVMe on the machine that runs the model. NFS/NAS is a staging source (`rsync` onto NVMe), never an inference mount. If the local tree is incomplete, fail rather than falling back to a network path.

`bin/serve.sh --check` expects 120 `model-*-of-00120.safetensors` shards and stock `config.json` still at 64/2048.
