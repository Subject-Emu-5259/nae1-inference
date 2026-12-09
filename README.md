# nae1-inference

Inference service for **NeuralAI — Nae1**, rebuilt 2026-10-21 for the
**SFT v8 assistant release** after the original repo was deleted. The
checkpoint has moved with each gated release since: v9, v10, v11, v12.2,
v13.2, v17, and now **SFT v19 (LoRA step-4600)**, serving since 2026-12-07.
The service contract was reconstructed from the original deployment's
live /health response and `serving/tool_protocol.py` in the NeuralAI
repo.

## Live

- **Chat with Nae 1 Flash:** https://neuralai-nae1.deandrewh26-d6e.workers.dev — the public chat site; this service is its inference backend
- **NeuralAI — the company:** https://neuralai.wasmer.app
- **The model:** [GitHub](https://github.com/Subject-Emu-5259/NeuralAI) · [Hugging Face](https://huggingface.co/Subject-Emu-5259/NeuralAI-Nae1)

Nae 1 Flash is the first of NeuralAI's three models — Nae 2 Vision and
Nae 3 Pro are the others.

## What it serves

- Checkpoint: `sft_v19_lora_step4600_bf16/` from
  [Subject-Emu-5259/NeuralAI-Nae1](https://huggingface.co/Subject-Emu-5259/NeuralAI-Nae1)
  (bf16 serving copy; 100,111,872 params; golden-40 35.5/40,
  tool calls 40/40, grounded answers 31/40, guardrail PPL 50.68 on
  the 50-doc set). The golden-40 bar is 36.0 — 35.5/40 does not meet
  it. Trained in-house by NeuralAI.
- Engine: native PyTorch `Nae1ForCausalLM`, bf16, CPU
- Downloads the checkpoint from Hugging Face at boot into `model_cache/`

## Serving

This same `server.py` runs on three legs, all serving the v19
checkpoint (verified live 2026-12-09 — each leg's `/health` reports
`nae1-sft-v19-lora-step4600 (bf16)`, step 4600, held-out PPL 50.68):

- **OpenShip** (`nae1-inference.opsh.io`) — the primary leg.
- **Fabric** — the Mac node and the VM node behind the Fabric
  switchboard (`nea1-fabric`), which routes chat and jobs to the
  nodes.
- **Render** (`nae1-inference`, Docker, repo branch `main`,
  auto-deploy on commit) — the fallback, serving the same checkpoint.

The API gateway's chat path tries Fabric first and falls back to
Render (`~/workspace/neuralai-api/worker.js`, `handleChatCompletions` —
"Fabric first"); OpenShip does not appear in that worker's chat
routing, only in its admin health check. **Modal is disabled**
(billing) — `modal_app.py` stays in the repo, but the Modal service
is not running and the workspace is not pointed at it.

## Endpoints

| Endpoint | Auth | Notes |
| --- | --- | --- |
| `GET /health` | public | Health check; model facts JSON (`status`, `model`, `step`, `heldout_ppl`) |
| `GET /v1/models` | public | OpenAI-shape model list (`nae1` — the public model id; `nea1-v17`, `nae1-v17`, and `nea1-v13.2` stay accepted as aliases) |
| `POST /chat` | `Authorization: Bearer $CHAT_TOKEN` | `{messages:[{role,content}], max_tokens?, temperature?, top_p?, namespace?}` → SSE stream of `data: {"text": <cumulative>, "done": bool}` lines ending `done: true, eos: true`. The stream opens with a `{"node": <name>}` frame and the done frame carries the serving `model` label. Runs the trained tool loop (max 3 rounds) |
| `POST /v1/chat/completions` | Bearer `$CHAT_TOKEN` | OpenAI-compatible completions (streaming + non-streaming) |
| `POST /generate` | Bearer `$CHAT_TOKEN` | `{prompt, max_tokens?\|max_new_tokens?, repetition_penalty?}` → `{text}` raw completion |
| `POST /abort` | Bearer `$CHAT_TOKEN` | Best-effort abort of an in-flight generation |
| `GET /diag` | Bearer `$DIAG_KEY` | readiness, uptime, model source |

## Tool loop

Prompts render through the checkpoint's own shipped chat template
(`tokenizer_config.json`). The generation prompt ends `NeuralAI:` with no
trailing space — the space fuses into the next ByteLevel token (4776, ' »'),
and a trailing space tokenizes off-distribution (see the model card).

System messages never render as model speech: the server extracts them
and prepends them as a bare preamble before the conversation (the
checkpoint template has no system role — every non-user message would
otherwise render as `NeuralAI:`).

Tools: `fetch` (public http(s) only, private addresses refused, result
truncated to 500 tokens) and `calc` (deterministic arithmetic, answered
without generation). `search` and `read_file` were removed from the
callable set on 2026-11-12 — the model can no longer call them.

## Deterministic layers

Several question classes never reach generation — they are answered
from code, so they are always right:

- **§8 calc + date + time.** Direct arithmetic (`8473 * 96`,
  `8473 times 96`), direct date questions (`what is today's date?`,
  `what is tomorrow?`), and direct time questions (`what time is
  it?`) are answered deterministically (America/Chicago). The time
  hook landed with v19 (2026-12-07). Fail-open: anything the
  detectors don't recognize falls through to the model.
- **Weather.** Direct weather questions (`what's the weather in
  Memphis?`) are answered from a live Open-Meteo fetch, never from
  the model's weights, and name their source and fetch time.
- **Identity.** Direct "who are you?" questions are answered
  deterministically from the model's identity.
- **Grounding guard.** Fetch answers are checked against the fetched
  page text before they are returned: a garbled or empty page gets an
  honest "I couldn't read that page", a claim the page doesn't support
  is corrected from the actual page text, and a claimed page result
  with no fetch behind it is refused.

## Memory

A `namespace` field on `/chat` (`user-<id>`) enables per-user memory:
the node recalls the user's stored facts before answering and remembers
explicit facts (name, preferences, projects) after the turn. Only the
VM node reaches the memory server today — other legs fail open with no
recall and no error. Secrets (passwords, keys, card numbers) are never
stored.

## Run locally

```bash
MODEL_DIR=/path/to/sft_v19_lora_step4600_bf16 CHAT_TOKEN=<redacted> python server.py
# PORT defaults to 10000
```

## Deploy

Render web service, Docker runtime, repo branch `main`, auto-deploy on
commit. Env vars on the service: `CHAT_TOKEN`, `DIAG_KEY` (secrets, set in
the Render dashboard — never in this repo). The Fabric nodes run the
same file: the VM node via `ensure_node.sh`, the Mac node from
`~/nea1-fabric-node/server.py`.
