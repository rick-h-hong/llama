# llama.cpp: Qwen3.8-27B + Qwen4-35B-A3B on AMD ROCm

A single [llama.cpp](https://github.com/ggml-org/llama.cpp) server in **router (multi-model) mode** that serves two models over one OpenAI-compatible API:

| Request model ID | Model | GGUF | Size | Role |
| --- | --- | --- | --- | --- |
| `qwen3.8` (alias `Qwen3.8`) | [Qwen3.8-27B, GSQ+RCO IQ3_S, with MTP head](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF) | `Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf` | 11.8 GB | main coding model — 98k context, MTP speculative decoding |
| `qwen4` (alias `Qwen4`) | [Qwen4-35B-A3B, GSQ+RCO IQ3_XXS](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | 15.5 GB (+41 GB n-gram table) | large MoE — 128k context, vision, MTP speculative decoding |

The stack is configured so only one model is resident at a time: `--models-max 1` makes the
router unload the idle model and load whichever one a request asks for, automatically. opencode
talks to the same endpoint for both, just using a different `model` field (`qwen3.8`, `qwen4`).

## Hardware requirements

| Resource | Minimum | Notes |
| --- | --- | --- |
| GPU VRAM | 16 GB | AMD ROCm GPU. `qwen3.8` keeps all 11.8 GB of weights on the GPU (q4_0 KV at 98k context); `qwen4` keeps ~9 GB of IQ3_XXS weights on the GPU — the 18 offloaded MoE layers, the token embedding and the 41 GB n-gram table live in system RAM — plus its q8_0 KV at 128k context. Both fit a 16 GB card. |
| System RAM | 64 GB | `qwen4`'s BF16 n-gram table is 41 GB and resident in RAM, plus the token embedding (~1 GB) and the offloaded MoE experts. With less RAM, uncomment the `load-mode = mmap` / `lazy-mode = auto` lines in the `qwen4` preset (see the comments in [`docker-compose.yml`](docker-compose.yml)) to page the large tensors in from disk on demand instead. |
| Disk | ~70 GB | Model files: 11.8 GB (Qwen3.8) + 15.5 GB (Qwen4 IQ3_XXS) + 41 GB (n-gram table) + 0.9 GB (vision projector). |

## Model notes

### Qwen3.8-27B (GSQ+RCO IQ3_S)

Non-uniform GSQ+RCO quantization from ISTA Austria's [DASLab](https://huggingface.co/ISTA-DASLab) —
11.8 GB, with the paper's task-lossless operating point at IQ3_S. The `-mtp` build also
carries the model's Multi-Token Prediction head (15 tensors, ~0.3% of the file); `spec-type
draft-mtp` enables speculative decoding from it.

### Qwen4-35B-A3B (GSQ+RCO IQ3_XXS)

[ISTA Austria DASLab's](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
non-uniform GSQ+RCO quantization of [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
(Apache 2.0): a 35B-parameter MoE with 3B active per token — 256 routed experts per layer
(8 active + 1 shared) — and hybrid attention (30 Gated DeltaNet linear-attention layers +
10 sparse-attention layers). The IQ3_XXS build (3.25 bpw, 15.5 GB) recovers **100.2%** of the
base model's task average over AIME25, GPQA-Diamond, LiveCodeBench v6, Terminal-Bench 2.1 and
DeepSWE — task-equivalent to the BF16 original. Qwen4 support needs a recent llama.cpp build
([ggml-org/llama.cpp#33626](https://github.com/ggml-org/llama.cpp/pull/33626)).

Layout quirks that shape the `qwen4` preset:

- **Two-file model.** File 1 holds the quantized weights; file 2 would be a 20.5B-parameter
  [n-gram embedding table](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/main/ngram/Qwen4-35B-A3B-ngram-BF16.gguf)
  (BF16, 41 GB; a [Q8_0 variant](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/main/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf)
  at 21.8 GB exists for tighter disks). Instead of the file-2-of-2 symlink dance, the preset
  loads the table directly with `ple = /models/Qwen4-35B-A3B-ngram-BF16.gguf`. The n-gram table
  and the BF16 token embedding live in **system RAM**, never in VRAM.
- **Partial CPU MoE offload.** `n-cpu-moe = 18` keeps 18 of the 40 MoE layers' experts in
  system RAM (`moe-cache-mib = 2048`); the GPU holds the rest plus attention, shared experts
  and the q8_0 KV cache — which is what lets the full 128k context fit. Budget accordingly:
  the n-gram table and the offloaded experts live in system RAM.
- **Vision + MTP.** The [vision projector](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/main/mmproj-Qwen4-35B-A3B-BF16.gguf)
  (`mmproj-Qwen4-35B-A3B-BF16.gguf`, 0.90 GB) enables image input (`no-mmproj-offload = on`);
  the model's built-in MTP layer powers `spec-type = draft-mtp` speculative decoding
  (34–55% token acceptance, ~1.1–1.3× faster per the model card).
- **Sampling defaults.** `temp = 1.0`, `top-p = 0.95`, `top-k = 20` are the base model's
  recommended thinking-mode defaults; `reasoning_effort` (`xhigh`/`high`/`low`/`off`, default
  `high`) can be set per request.

## Download

```sh
# Directory that holds the GGUF models — set this to the host path configured in
# docker-compose.yml's volumes: (mounted read-only at /models in the container).
MODELS_DIR=/path/to/your/models
mkdir -p "$MODELS_DIR"

# main coding model (ISTA Austria DASLab GSQ+RCO, MTP build)
hf download ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf \
    --local-dir "$MODELS_DIR"

# Qwen4-35B-A3B: IQ3_XXS build + BF16 n-gram table + vision projector
#   n-gram table:   https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/main/ngram/Qwen4-35B-A3B-ngram-BF16.gguf
#   vision projector: https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/main/mmproj-Qwen4-35B-A3B-BF16.gguf
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF \
    --include "*IQ3_XXS*.gguf" "ngram/*BF16*" "mmproj-*" \
    --local-dir "$MODELS_DIR"

# the preset loads the n-gram table via `ple` from the top of the models dir
mv "$MODELS_DIR/ngram/Qwen4-35B-A3B-ngram-BF16.gguf" \
   "$MODELS_DIR/Qwen4-35B-A3B-ngram-BF16.gguf"
```

## How the model swap works

- **Router mode.** `llama-server` runs as a router that spawns a child server per model,
  driven by the preset file `models.ini` (embedded in [`docker-compose.yml`](docker-compose.yml)
  as a named config and mounted at `/run/configs/models.ini`). Each `[section]` names one
  model; the section name — plus any `alias =` lines — are the IDs you use in API requests.
- **`--models-max 1`.** At most one model is ever loaded. When a request comes in for the
  other model, the router queues it, unloads the idle (least-recently-used) model once its
  in-flight requests finish, and loads the requested one.
- **`load-on-startup`**: `qwen3.8` is lazy (`false`) — nothing sits in VRAM at boot and the
  first request pays a one-off load cost. `qwen4` is `true`, so it is resident from startup;
  a request for `qwen3.8` evicts it (LRU) and loads on demand.

Optional knobs, if you want them (add to the `command:` list):

- `--sleep-idle-seconds N` — offload the resident model entirely after N idle seconds, so
  an idle server holds ~0 VRAM (the next request reloads it).
- `--models-memory-margin N` — keep N MiB free per device when loading; the router unloads
  LRU models until the new one fits.

## Running

```sh
docker compose up -d
```

The compose file assumes a ROCm/AMD GPU: the `full-rocm` image, `/dev/kfd` and `/dev/dri`
device passes, and a read-only mount of the host models directory (path set in the
compose file's `volumes:`) at `/models` (container). If model + KV cache don't fit, lower the pinned `ctx-size` in `models.ini` — or
drop it entirely and let the server auto-fit the largest context that fits. The `qwen4`
preset instead pins `ctx-size = 131072` and buys room by keeping 18 of the 40 MoE layers'
experts in system RAM.

## Using the API

```sh
curl http://localhost:11434/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8",
    "messages": [
      {"role": "user", "content": "Hello!"}
    ]
  }'
```

- List models and their load state: `curl http://localhost:11434/v1/models`
- Force a swap on demand:
  ```sh
  curl -X POST http://localhost:11434/models/load \
    -H 'Content-Type: application/json' -d '{"model": "qwen3.8"}'

  curl -X POST http://localhost:11434/models/unload \
    -H 'Content-Type: application/json' -d '{"model": "qwen4"}'
  ```

## Environment

The GGUF files live in the host directory configured in [`docker-compose.yml`](docker-compose.yml)'s
`volumes:` entry, mounted read-only at `/models` inside the container. Point that host path
at wherever you put the models (see Download above) — no environment variable is needed.