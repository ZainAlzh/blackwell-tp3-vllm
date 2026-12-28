# blackwell-tp3-vllm

Field report and reproducible vLLM overlays for serving **GLM-5.3-Flash-NVFP4** on **3x RTX PRO 6000** (Blackwell `sm_120`, 96 GB each) with **tensor-parallel 3**.

Land config: **Marlin + MTP-5 + bf16 KV + Triton sparse MLA (`TRITON_MLA_SPARSE`)**. Quality gate passed (`glm45` reasoning split, `get_weather` tool calling, GSM8K 5/5). Single-stream decode on a 128-token count stream: **342.5 tok/s** (274.5 wall tok/s, 0.096 s TTFT).

![Land card](assets/hero.png)

This repo ships the sanitized launcher, the SM120 and TP=3 vLLM overlays that make 3-way tensor parallelism legal without touching the checkpoint tree, the full A/B ladder (including failed backends and dead ends), the quality/speed probe, and the raw JSON results. Weights are not included.

## Land (2026-08-28)

| Knob | Value |
|---|---|
| Weights | LibertAIDAI GLM-5.3-Flash-NVFP4 (routed experts NVFP4; KDA / MLA / vision / MTP / embeddings stay BF16) |
| Image | `vllm/vllm-openai:glm53-flash-x86_64-cu130@sha256:2e771fa6...362ab703` |
| Parallel | TP3, PP1 · util 0.90 · `max-model-len` 262144 · 2 seats |
| Pad | 64->**66** heads · 2048->**2112** MoE · vocab **154880** (do not pad vocab) |
| Spec | MTP-5 (CUDA graphs on; mean accept length 3.93, 59% draft accept) |
| MoE | Marlin |
| KV | `bfloat16` · ~1.18M tokens |
| Attention | `TRITON_MLA_SPARSE` |
| Parsers | `glm45` reasoning · `glm47` tools |
| Thinking | default on · `reasoning_effort=high` (GLM template: only `low` / `high`; anything else becomes `max`) |

Quality gate on every kept trial: `glm45` reasoning split, `get_weather` tool call, and GSM8K 5/5 (a fast regression smoke gate, not a full benchmark).

**Measurement caveat:** The **342.5 tok/s** single-stream rate is on the deterministic 128-token counting probe with MTP-5, where predictable token sequences inflate speculative acceptance length to ~3.93 (59% draft accept). Non-counting 512-token NVFP4 decode rates were not retained before the 3x RTX PRO 6000 hardware was retired. Use `probes/bench.py --suite full` on live hardware to measure non-counting code generation, multi-step math reasoning, structured JSON, and long-context workloads alongside the original counting smoke probe.

**Do not claim first.** **Do not claim we beat 4x GB300 DFlash2 (355 tok/s, different stack and prompt).** MTP-5 on this box sits in the same band as Inco's 4x GB300 MTP-7 (283) on a different prompt regime and well above published DGX Spark and 8x MI355X concurrency-1 interactivity.

![MTP A/B](reports/2026-08-28/mtp-ab.png)

![Published compare](reports/2026-08-28/compare.png)

Full write-up: [docs/PATCH_SUMMARY.md](docs/PATCH_SUMMARY.md) · [docs/SPEED.md](docs/SPEED.md) · [docs/QUALITY.md](docs/QUALITY.md) · [docs/HARDWARE.md](docs/HARDWARE.md) · [docs/OVERLAYS.md](docs/OVERLAYS.md) · [LADDER.md](LADDER.md).

## Reproduce

1. Copy the NVFP4 snapshot onto **local NVMe** on the GPU box. Do not serve from NFS.
2. Confirm stock `config.json` is still 64 heads / 2048 MoE. The padded config is a read-only bind-mount; the checkpoint tree is never mutated.
3. Verify overlays, weights, and image, then launch:
   ```sh
   ./bin/serve.sh --check
   ./bin/serve.sh
   ```
4. Probe quality and single-stream decode speed (prints JSON to stdout; pass `--out <path>` to append to a report file; pass `--suite full` to also run non-counting code, reasoning, structured JSON, and long-context workloads):
   ```sh
   BASE_URL=http://127.0.0.1:8001/v1 python3 probes/bench.py
   BASE_URL=http://127.0.0.1:8001/v1 python3 probes/bench.py --suite full
   ```

Defaults match the land. Failed backends stay in `LADDER.md`, not in the launcher.

## Offline verification (CPU-only)

You can verify all overlay invariants, launcher checks, probe scoring, report math, and chart regeneration on any Linux or macOS machine without GPUs or weights:

```sh
./bin/serve.sh --check-overlays
pytest -v
```

## Layout

```
bin/serve.sh              sanitized land launcher (binds 127.0.0.1:8001 by default)
overlay-sm120/            SM120 NoPE + kpool + TP3 model/mtp + Triton sparse MLA + b12x clamp
overlay-tp3/              vocab pad + weight loader + padded config.json
probes/bench.py           stdlib-only quality + 128-token decode probe
reports/2026-08-28/       raw A/B JSON + generated charts
scripts/make_charts.py    reproducible matplotlib chart generator
docs/                     hardware, quality, speed, overlay notes
tests/                    CPU-only pytest verification suite
```

## License

Apache-2.0 for this tree. Overlays are modified vLLM (Apache-2.0). See [NOTICE](NOTICE).
The NVFP4 weights and any DFlash2 draft (CC BY-NC-ND) are **not** shipped.

Related local-inference work: [`Cohorra/cohorra-ds41-fast`](https://github.com/Cohorra/cohorra-ds41-fast) · [`Cohorra/dgx-spark-networking`](https://github.com/Cohorra/dgx-spark-networking) · [github.com/ZainAlzh](https://github.com/ZainAlzh)
