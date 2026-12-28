# Overlays

Two trees. Both are bind-mounted over the vLLM image. The 182 GiB checkpoint is never written.

For a 30-second code-review index listing every modified symbol, exact line range, and upstream delta across all 14 Python overlay files (verified against disk in CI), see [PATCH_SUMMARY.md](PATCH_SUMMARY.md) and [patch-manifest.json](patch-manifest.json).

## `overlay-sm120/` (land)

| File | Why |
|---|---|
| `models/glm5next/nvidia/model.py` | TP3 head/MoE pad (66 / 2112). NoPE `buffer_width` for SM120. Contains inert `DFLASH2-AUX-CAPTURE` taps (no-op without a DFlash2 drafter). |
| `models/glm5next/nvidia/mtp.py` | MTP path aligned with the padded model. |
| `v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py` | SM120 NoPE: `self.rope_pad = 64`, `supports_dense_mha_prefill = False`. |
| `v1/attention/backends/mla/flashinfer_mla_sparse.py` | Sparse MLA companion. |
| `v1/attention/backends/mla/triton_mla_sparse.py` + `ops/triton_mla_sparse_kernel.py` | Land attention: `TRITON_MLA_SPARSE`. |
| `v1/attention/backends/registry.py` | Register SM120 / Triton sparse backends. |
| `platforms/cuda.py` | sm_120 capability wiring. |
| `model_executor/layers/sparse_attn_indexer_kpool.py` | `select_k - 1` trim (must appear twice). |
| `model_executor/layers/fused_moe/experts/flashinfer_b12x_moe.py` | B12X path + `swiglu_limit` (kept mounted; land MoE is Marlin). |
| `model_executor/layers/fused_moe/oracle/nvfp4.py` | `FLASHINFER_B12X` on the clamp allowlist. |

`bin/serve.sh --check` asserts the pad comments, `buffer_width`, kpool trim, rope_pad, and B12X clamp strings.

## `overlay-tp3/` (vocab / loader)

| File | Why |
|---|---|
| `config.padded.json` | Runtime `config.json` bind-mount: 66 / 2112 / vocab 154880. |
| `model_executor/layers/vocab_parallel_embedding.py` | Vocab-parallel embed for the unpadded 154880 vocab on TP3. |
| `model_executor/model_loader/weight_utils.py` | Loader tolerance for padded dims vs shard sizes. |
| `model_executor/parameter.py` | Parameter load path used by the pad. |

## Not in this repo

Failed experiments stay in [LADDER.md](../LADDER.md):

- Fused draft-metadata overlays (`indexer.py`, `sparse_mla_attention.py`, `flashmla_sparse.py`)
- Community DFlash2 vLLM tree (registry, `qwen3_dflash2`, speculator, kv_cache_utils)

Those files are how we lost 16% or failed to boot. They are not the land.
