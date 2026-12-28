# A/B ladder (2026-08-28)

Quality first. Speed only counts after glm45 split, `get_weather`, and GSM8K 5/5.

Decode = 128-token count stream, thinking **off in that request only**. Live thinking default stays high.

Source: [reports/2026-08-28/glm-moe-ab.json](reports/2026-08-28/glm-moe-ab.json).

## MoE backends (MTP-4 era unless noted)

| Label | Boot | Quality | GSM8K | Decode | Wall | Notes |
|---|---|---|---|---:|---:|---|
| marlin | ok | pass | 5/5 | 298.8 | 247.6 | keep |
| humming | ok | pass | 5/5 | 267.0 | 221.7 | slower |
| flashinfer_b12x | ok (2nd) | pass | 5/5 | 279.3 | 66.6 | TTFT 1.47s; pad 2304 was a dead end (reverted) |
| flashinfer_cutlass | ok | **fail** | 0/5 | 68.1 | 65.3 | garbage tokens |
| flashinfer_trtllm | dead | n/a | n/a | n/a | n/a | SM100 cubin / device reject |
| flashinfer_cutedsl | dead | n/a | n/a | n/a | n/a | SM100 cubin |
| vllm_cutlass | dead | n/a | n/a | n/a | n/a | boot dead |

![MoE backends A/B](reports/2026-08-28/moe-ab.png)

## Spec depth (Marlin, graphs on, bf16 KV, Triton sparse MLA)

| Label | Quality | GSM8K | Decode | Wall | Keep? |
|---|---|---|---:|---:|---|
| marlin_mtp4 | pass | 5/5 | 277.0 | 231.5 | baseline |
| **marlin_mtp5** | pass | 5/5 | **342.5** | **274.5** | **land** |
| marlin_mtp6 | pass | 5/5 | 343.0 | 274.2 | tie; last-slot accept ~14% (do not keep) |
| marlin_mtp5_fused | pass | 5/5 | 287.5 | 238.7 | -16% vs MTP-5; reverted |
| marlin_dflash2 | dead | n/a | n/a | n/a | `32 % tp_size` in DFlash2 drafter; vLLM ignores `draft_tensor_parallel_size=1` |

MTP-5 acceptance (this box): mean length **3.93**, draft accept **59%**, per-slot ~90 / 76 / 57 / 43 / 26%. Do not try MTP-7.

## What not to ship as land

- **2304 MoE pad:** b12x-only. Marlin wants **2112**.
- **Fused multi-step draft metadata:** quality passed, speed lost. Do not flip the flags without the kpool circular remap, and do not ship those overlays as the land.
- **DFlash2 on vLLM TP3:** official card is SGLang. Image has DFlash1; community DFlash2 overlay boots then dies on head divisibility. Next try would be pad drafter 33/9 or real draft-TP1 (not started).
- **SM100 FlashInfer cubins** on `sm_120`.
- Community "GLM-5" ~100 tok/s on 8x PRO 6000: different, larger model.

## Dirty restore note

After the DFlash2 bounce-and-restore, leftover overlay mounts can drop a clean MTP-5 re-measure to **312-327** decode. Published land is the **clean A/B 342.5**. A clean bounce (no DFlash binds) is the way to re-freeze the published number.
