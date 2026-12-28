# Speed

## Land number

**342.5 decode tok/s** · **274.5 wall tok/s** · TTFT **0.096 s**

Method: OpenAI-compatible stream, 128 `completion_tokens` on a "count 1 to 80" prompt, thinking **off in that request**. Decode = `(completion_tokens - 1) / (elapsed - ttft)` (inter-token decode rate after the first token arrives).

> **Methodology caveat (read before comparing):** The **342.5 tok/s** single-stream rate was measured on the deterministic counting smoke probe (`"Count from 1 to 80..."`) with MTP-5 enabled. Highly predictable integer sequences inflate speculative draft acceptance (mean accepted length ~3.93, 59% draft accept), so real-world prose, code, and reasoning workloads will decode slower than 342.5 tok/s depending on prompt entropy. Likewise, the 5-problem GSM8K check is a fast regression smoke gate (designed to catch broken kernels like `flashinfer_cutlass` scoring 0/5), not a full benchmark evaluation. Non-counting 512-token NVFP4 decode rates were not retained before the 3x RTX PRO 6000 host was retired; `probes/bench.py --suite full` now ships non-counting code generation, multi-step math reasoning, structured JSON, and long-context workloads so anyone reproducing this stack on Blackwell hardware can capture realistic rates alongside the original smoke probe.

Published land is the **clean A/B** (`marlin_mtp5` in [glm-moe-ab.json](../reports/2026-08-28/glm-moe-ab.json)). After a later DFlash2 bounce-and-restore, leftover binds measured **312-327**. Treat 342.5 as the land; re-freeze with a clean launcher if you need a live screenshot.

MTP-5 acceptance on this box: mean accepted length **3.93**, draft accept **59%**, last slot ~**26%**. MTP-6 tied at 343.0 tok/s with last-slot ~14% (not worth the extra draft).

## Same-box A/B (decode tok/s)

| Trial | Decode |
|---|---:|
| Marlin, MTP-4 (early) | 298.8 |
| Hummingbird | 267.0 |
| FlashInfer B12X | 279.3 |
| Marlin MTP-4 (graphs + bf16 + Triton) | 277.0 |
| **Marlin MTP-5** | **342.5** |
| Marlin MTP-6 | 343.0 |
| Marlin MTP-5 + fused draft-meta | 287.5 |
| FlashInfer CUTLASS (quality fail) | 68.1 |

Graphs matter. An earlier eager + MTP-4 pass was ~57 tok/s; MTP off was ~17. Do not publish eager numbers as the land.

## Published comparisons (methods differ)

| Deploy | Box | Stack | Spec | tok/s | Method |
|---|---|---|---|---:|---|
| **This land** | 3x RTX PRO 6000 | vLLM NVFP4 TP3 | MTP-5 | **342.5** | 128-token count stream, think off |
| Inco card | 4x GB300 | SGLang FP8 + TRT-LLM | MTP-7 | 283 | GSM8K, thinking Max, long completions |
| Inco card | 4x GB300 | SGLang + FA4 draft | DFlash2-7 | 355 | same Inco eval |
| SGLang cookbook | 8x MI355X | SGLang FP8 TP8 | no MTP listed | ~146 / user | 1K/1K ignored-EOS, TPOT->tok/s |
| Community Spark | 2x DGX Spark | vLLM / SGLang NVFP4 | MTP / DFlash2 | 22-47 | field reports |
| Community Spark | 4x DGX Spark TP4 | vLLM NVFP4 | DFlash2 / MTP | 36-68.5 | field reports |

Sources (2026-08-28): [incoai/GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2), SGLang PR 36732, NVIDIA Spark forum writeups, tonyd2wild Spark recipes.

Read this as: 3x PRO 6000 MTP-5 is a **strong single-stream land** vs published Spark and vs Inco's GB300 MTP. Ceiling above us is Inco DFlash2 355 on GB300. Do **not** mix in community "GLM-5" (~100 tok/s on 8x PRO 6000): different model.
