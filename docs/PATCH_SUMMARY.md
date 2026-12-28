# Patch Summary (30-Second Review Index)

`bin/serve.sh` bind-mounts 14 Python overlay files (9,487 LOC total, plus `overlay-tp3/config.padded.json` at 361 LOC) directly onto the pinned vLLM image so the 182 GiB checkpoint tree is never modified. Because Docker bind-mounts replace whole `.py` files, most lines in those files are unmodified upstream vLLM.

This document and the machine-readable [patch-manifest.json](patch-manifest.json) index **every** modified symbol, exact line range, and upstream delta across all 14 Python files. `tests/test_overlays.py` mechanically verifies that every path, line count, AST symbol, and line-range anchor in `patch-manifest.json` matches the files on disk.

## The 4 surgical patch groups

1. **TP=3 non-power-of-two geometry & zero-pad loaders (4 modified files + padded config):**
   GLM-5.3-Flash ships 64 attention/KDA heads, 2048 MoE intermediate width, and 154880 vocab, none of which are divisible by 3. The overlays pad heads to **66** (22/rank), MoE intermediate to **2112** (704/rank), and dynamic embedding padding to `lcm(64, 3) = 192` while leaving `vocab_size = 154880` untouched on disk. Zero-pad-before-narrow loaders supply the extra zero rows/cols for rank 2 without rewriting any checkpoint safetensors shard.
2. **SM120 Triton split-KV sparse MLA backend (2 new files + 2 modified wiring files):**
   Stock FlashMLA sparse kernels target SM90/SM100 and fail on Blackwell `sm_120` (RTX PRO 6000) and on pure-NoPE 512-dim MLA (`qk_rope_head_dim = 0`). `triton_mla_sparse.py` + `triton_mla_sparse_kernel.py` add `TRITON_MLA_SPARSE`, registered in `registry.py` and wired into SM120 priority/alignment in `platforms/cuda.py`. This is the **land** attention backend.
3. **SM120 kpool width alignment & FlashInfer SM120 companion (4 modified files):**
   `sparse_attn_indexer_kpool.py` trims `select_k - 1` pools before appending incomplete-pool tail tokens in both prefill and decode, paired with `buffer_width = topk_tokens` (2048) in `model.py` and `mtp.py`. `flashinfer_mla_sparse.py` and `flashinfer_mla_sparse_sm120.py` keep the companion SM120 FlashInfer sparse path viable (NoPE `rope_pad = 64`, TP=3 boundary head pad `22 -> 32`, `int8` workspace).
4. **Optional FlashInfer B12X SwiGLU clamp (2 modified files):**
   `flashinfer_b12x_moe.py` and `oracle/nvfp4.py` wire GLM `swiglu_limit` onto `swigluoai_uninterleave`, share one `B12xMoEWrapper` across layers to prevent SM120 workspace OOM, and add `FLASHINFER_B12X` to `NVFP4_BACKENDS_WITH_CLAMP`. Kept mounted for A/B reproducibility; the land MoE backend is **Marlin**.

## Complete file-by-file symbol index (all 14 Python overlays)

| File | Kind | Role | Modified Symbols & Exact Lines | What Changed vs Stock vLLM |
|---|---|---|---|---|
| `overlay-sm120/models/glm5next/nvidia/model.py` | modified | land | `Glm5NextModel.__init__` (L589-617, L638-660, L666-678), `Glm5NextModel.forward` (L746-799), `Glm5NextModel.load_weights` (L805-835, L947-994), `Glm5NextForCausalLM.__init__` (L1011-1021), `Glm5NextForCausalLM.get_mamba_state_shape_from_config` (L1079-1089), `Glm5NextForConditionalGeneration` (L1119-1121) | Pad 64->66 heads and 2048->2112 MoE for TP=3; keep `buffer_width = topk_tokens` (2048); set `vocab_pad = lcm(64, tp) = 192` on embed and LM head; pad KDA Mamba state shape; add `_pad_loaded` zero-pad loader wrapper; retain inert `DFLASH2-AUX-CAPTURE` EAGLE-3 hook (no-op on MTP-5 land). |
| `overlay-sm120/models/glm5next/nvidia/mtp.py` | modified | land | `Glm5NextMultiTokenPredictorLayer.__init__` (L56-69) | Size MTP `topk_indices_buffer` from `buffer_width = topk_tokens` (rounded to `BLOCK_N=128`, i.e., 2048) to match target model and kpool trim. |
| `overlay-sm120/model_executor/layers/sparse_attn_indexer_kpool.py` | modified | land | `sparse_attn_indexer_kpool` (L579-584, L873-878) | Pass `pool_ids[:, : select_k - 1]` to `expand_pools_and_append_tail` in both prefill and decode so expanded pools plus tail stay within 2048 slots. |
| `overlay-sm120/v1/attention/backends/mla/triton_mla_sparse.py` | **added** | land | `TritonMLASparseImpl` (L44-124), `TritonMLASparseBackend` (L127-151) | New `TRITON_MLA_SPARSE` backend inheriting `FlashMLASparseImpl` plumbing and swapping the bf16 kernel for Triton split-KV with init-time autotune warmup; supports head sizes `[512, 576]` and arbitrary local head counts. |
| `overlay-sm120/v1/attention/ops/triton_mla_sparse_kernel.py` | **added** | land | `_sparse_mla_compute_tile` (L50-161), `_sparse_mla_kernel_final` (L166-234), `_sparse_mla_kernel_split` (L242-333), `_sparse_mla_merge_kernel` (L337-408), `triton_mla_sparse_attention` (L431-562) | New Triton split-KV sparse MLA kernels with compile-time `BLOCK_DPE` pruning for pure-NoPE 512-dim MLA and finite sentinel masking for empty blocks. |
| `overlay-sm120/v1/attention/backends/registry.py` | modified | land | `AttentionBackendEnum` (L77-80, L86-88) | Register `FLASHINFER_MLA_SPARSE_SM120` and `TRITON_MLA_SPARSE`. |
| `overlay-sm120/platforms/cuda.py` | modified | land | `_get_backend_priorities` (L131-136), `CudaPlatformBase._get_indexer_block_alignment` (L446-450) | Add `device_capability.major == 12` MLA backend priority list and constrain SM120 kpool paged-MQA page sizes to 64. |
| `overlay-sm120/v1/attention/backends/mla/flashinfer_mla_sparse.py` | modified | sm120_fallback | `FlashInferMLASparseTRTLLMBackend.supports_compute_capability` (L92-93), `FlashInferMLASparseSM120Backend` (L157-250), `FlashInferMLASparseMetadataBuilder.__init__` (L295-302), `_get_workspace_buffer` (L316-326) | Enable major 12 capability, define `FlashInferMLASparseSM120Backend` (`fp8_ds_mla` 656-byte KV shape, `index_topk=2048`), add non-power-of-two head threshold fallback (22 heads/rank), and allocate `int8` shared workspace. |
| `overlay-sm120/v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py` | modified | sm120_fallback | `FlashInferMLASparseSM120Impl` (L33-37), `__init__` (L76-86), `forward_mqa` (L125-146), `do_kv_cache_update` (L203-216) | Set `supports_dense_mha_prefill = False`, pad NoPE `rope_pad = 64` (512->576), zero-pad TP=3 local heads `22 -> 32` at kernel boundary (`_LEGAL_SM120_HEADS`), and zero-fill `k_pe` on KV cache update. |
| `overlay-sm120/model_executor/layers/fused_moe/experts/flashinfer_b12x_moe.py` | modified | optional_b12x | `FlashInferB12xExperts.__init__` (L92-100), `FlashInferB12xExperts._ensure_wrapper` (L247-290) | Route `swiglu_limit` through `swigluoai_uninterleave` and share cached `B12xMoEWrapper` across layers via `_WRAPPER_CACHE` to avoid per-layer SM120 workspace OOM. |
| `overlay-sm120/model_executor/layers/fused_moe/oracle/nvfp4.py` | modified | optional_b12x | `select_nvfp4_moe_backend` (L192-201, L261-272) | Add `FLASHINFER_B12X` to `NVFP4_BACKENDS_WITH_CLAMP` and update error message allowlist. |
| `overlay-tp3/model_executor/layers/vocab_parallel_embedding.py` | modified | land | `VocabParallelEmbedding.__init__` (L266-274) | Bump `padding_size` to `lcm(padding_size, tp_size)` (192 for TP=3) when `padding_size % tp_size != 0` so unpadded 154880 vocab divides evenly in both main model and MTP draft. |
| `overlay-tp3/model_executor/model_loader/weight_utils.py` | modified | land | `row_parallel_weight_loader` (L1252-1261), `sharded_weight_loader` (L1275-1284) | Zero-pad `loaded_weight` along shard axis before `narrow()` whenever `start_idx + shard_size` exceeds stored tensor size. |
| `overlay-tp3/model_executor/parameter.py` | modified | land | `_pad_then_narrow` (L33-50), `_ColumnvLLMParameter.load_column_parallel_weight` (L169-175), `load_merged_column_weight` (L191-197), `load_qkv_weight` (L215-222), `RowvLLMParameter.load_row_parallel_weight` (L241-251) | Add `_pad_then_narrow` helper and apply it to column, merged-column, QKV, and row parameter loaders (fixes rank-2 MoE row shards reading 1408..2112 from 2048-wide disk tensors). |

## Config bind-mount (`overlay-tp3/config.padded.json`)

| JSON Path | Line | Stock Checkpoint | Bind-Mounted Value |
|---|---:|---:|---:|
| `text_config.linear_attn_config.num_heads` | 127 | 64 | 66 |
| `text_config.moe_intermediate_size` | 232 | 2048 | 2112 |
| `text_config.num_attention_heads` | 238 | 64 | 66 |
| `text_config.num_key_value_heads` | 241 | 64 | 66 |
| `text_config.vocab_size` | 259 | 154880 | 154880 (unchanged) |
| `text_config.linear_num_heads` | 260 | 64 | 66 |
