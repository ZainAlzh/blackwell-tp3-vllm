# Quality gate

A trial is a land candidate only if **all three** pass. Speed is measured after.

## 1. Reasoning split (`glm45`)

Chat completion with thinking on. The parser must put the answer in `content` and reasoning in `reasoning`. Probe target: “capital of France” → content `The capital of France is Paris.`

`--reasoning-parser glm45`. Do not use a generic `glm` parser.

GLM’s chat template only honors `reasoning_effort` in `{low, high}`. Any other string becomes **max**. Land default is `high`.

Known leftover: `enable_thinking:false` can still leak a planning sentence (“The user wants me to…”) into `content` on some prompts. The speed probe uses a count stream; quality scoring ignores that leak.

## 2. Tools (`glm47`)

`--enable-auto-tool-choice --tool-call-parser glm47`. Probe: `get_weather` for Boston must emit a tool call, not a prose forecast.

`--tool-call-parser glm` silently drops tool calls on this image. Keep `glm47`.

## 3. GSM8K ×5

Five grade-school word problems, numeric extract, exact match. Land and every kept MoE/MTP trial: **5/5**.

`flashinfer_cutlass` booted and then scored **0/5** with handle-loop garbage. Boot ≠ quality.

## Vision

The card is image-text. This A/B did not re-score vision. MM encoder is `--mm-encoder-tp-mode data`. Treat vision as un-reverified after the TP3 pad.

## Probe

```bash
BASE_URL=http://127.0.0.1:8001/v1 python3 probes/bench.py
```

The speed half of the probe turns thinking **off for that request only**. The serve default stays thinking-on / high.
