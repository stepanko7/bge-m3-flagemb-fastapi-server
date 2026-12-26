# bge-m3-flagemb-fastapi-server

A small FastAPI service around [BGE-M3](https://huggingface.co/BAAI/bge-m3). It
loads the model once at startup and exposes dense, sparse lexical and optional
ColBERT vectors from a single HTTP endpoint, so indexing clients do not each pay
the ~2.3 GB model load.

This is the embedding backend for
[localRAG](https://github.com/stepanko7/localRAG), but the HTTP API is usable by
any client.

Status: working prototype. No performance or quality numbers are claimed;
measure throughput, latency and retrieval quality on your own hardware and
corpus.

## Branches: CPU and ROCm

The repository now has two hardware-specific branches on top of `main`. Each
branch ships its own `requirements.txt`, `pyproject.toml`, `Dockerfile`,
`docker-compose.bge-m3.yml` and `build_cont.sh`, so pick the branch that matches
the machine that will run the service.

| Branch | Target hardware | PyTorch / dependencies | Compose project | Container | Image |
|---|---|---|---|---|---|
| `cpu_branch` | Any x86_64 Linux CPU | CPU-only PyTorch from the PyTorch CPU wheel index, generated with `uv` | `bge-cpu` | `bge-m3-cpu` | `bge-m3-server-cpu:latest` |
| `rocm_branch` | AMD Radeon AI PRO R9700 (`gfx120X-all`), ROCm | ROCm nightly PyTorch (`torch==2.13.0a0+rocm7.13.0a20260416`) and ROCm SDK wheels | `bge-rocm` | `bge-m3-rocm` | `bge-m3-server-rocm:latest` |

`main` still contains the original CPU-oriented prototype (with `uv` as the
primary local setup path). The two new branches both install from
`requirements.txt` inside the Docker image.

The branches are meant to be checked out one at a time and built separately.
The distinct image names, container names and Compose project names
(`bge-cpu` vs `bge-rocm`) keep the two deployments separate on disk, but the
Compose files both publish port `7997`. Run one at a time or change the host
port mapping if you want both running on the same host.

### Switching branches

```bash
git fetch origin

# CPU deployment
git checkout cpu_branch

# AMD ROCm deployment
git checkout rocm_branch
```

### Building and running

Both branches provide the same `build_cont.sh` helper, which starts the Compose
stack with the branch-specific project name:

```bash
chmod +x build_cont.sh
./build_cont.sh

# Equivalent on cpu_branch:
docker compose -p bge-cpu -f docker-compose.bge-m3.yml up -d --build

# Equivalent on rocm_branch:
docker compose -p bge-rocm -f docker-compose.bge-m3.yml up -d --build
```

Check readiness and stop the service with:

```bash
curl http://localhost:7997/health
docker compose -p bge-cpu -f docker-compose.bge-m3.yml down        # cpu_branch
docker compose -p bge-rocm -f docker-compose.bge-m3.yml down       # rocm_branch
```

### ROCm branch notes

The `rocm_branch` Docker image installs the minimal runtime libraries needed by
the self-contained ROCm/HIP wheels (`libatomic1`, `libgomp1`, `libnuma1`,
`libdrm2`, `libdrm-amdgpu1`, `libelf1`) and defaults to GPU settings:

- `DEVICE=cuda:0` — ROCm PyTorch exposes HIP devices through the CUDA API, so
  the existing `cuda` device names are used.
- `USE_FP16=true`, `BATCH_SIZE=64`, `HIP_VISIBLE_DEVICES=0`.
- Compose passes `/dev/kfd` and `/dev/dri` into the container and adds the
  `render` and `video` groups. The committed GIDs are `983` and `987`; check
  your host with `getent group render video` and update `group_add` in
  `docker-compose.bge-m3.yml` if they differ.
- The build uses `uv` 0.13.12 in the image because it supports the AMD
  `amdclang++` console scripts in the ROCm SDK wheels.
- Requires an x86_64 Linux host with a supported AMD GPU and ROCm kernel driver.

### CPU branch notes

The `cpu_branch` Docker image installs CPU-only PyTorch from
`https://download.pytorch.org/whl/cpu` and keeps the original CPU defaults:
`DEVICE=cpu`, `USE_FP16=false`, `BATCH_SIZE=16`. No GPU devices or special
groups are passed to the container.

## API

### `GET /health`

Returns `200` once the model is loaded:

```json
{"status": "ok", "model": "BAAI/bge-m3"}
```

Returns `503` while the model is unavailable. The process does not accept
requests until startup has loaded the model, so this is mostly a readiness
guard.

### `POST /embeddings`

Request:

```json
{
  "input": ["first text", "second text"],
  "return_dense": true,
  "return_sparse": true,
  "return_colbert": false,
  "max_length": 1024
}
```

- `input` — one or more non-empty strings.
- `return_dense` — 1024-dimensional dense vectors.
- `return_sparse` — sparse lexical weights as parallel `indices` / `values`
  arrays. The indices are model token ids, not vocabulary strings.
- `return_colbert` — per-token ColBERT vectors; off by default because the
  response is much larger.
- `max_length` — per-request token limit, `8`–`8192`.

At least one of `return_dense`, `return_sparse` or `return_colbert` must be
true; otherwise the service returns `400`.

Response shape (vectors abbreviated):

```json
{
  "model": "BAAI/bge-m3",
  "data": [
    {
      "index": 0,
      "dense": [0.0123, -0.0456, "..."],
      "sparse": {"indices": [101, 2345], "values": [0.81, 0.42]},
      "colbert": null
    }
  ]
}
```

`data` preserves the order of `input`. `index` is the position within that
request.

Example:

```bash
curl -s http://localhost:7997/embeddings \
  -H 'Content-Type: application/json' \
  -d '{
    "input": ["hybrid retrieval combines dense and lexical signals"],
    "return_dense": true,
    "return_sparse": true
  }'
```

## Quickstart with Docker

Prerequisites: Docker with Compose v2 and room for the model weights. See the
branch table above for hardware requirements.

```bash
git clone https://github.com/stepanko7/bge-m3-flagemb-fastapi-server.git
cd bge-m3-flagemb-fastapi-server

# Choose the branch for your hardware:
git checkout cpu_branch    # CPU
# or
git checkout rocm_branch   # AMD ROCm (R9700)

docker compose -f docker-compose.bge-m3.yml up -d --build
docker compose -f docker-compose.bge-m3.yml logs -f
```

Or use the branch helper, which also sets the branch-specific Compose project
name:

```bash
./build_cont.sh
```

The first start downloads BGE-M3 (~2.3 GB) into the host cache mounted at
`/data/hf_cache` (by default `~/.cache/huggingface`). Later starts reuse it.
Wait for the model to load before the first request:

```bash
curl http://localhost:7997/health
```

Stop the service with:

```bash
docker compose -f docker-compose.bge-m3.yml down
```

To change model or runtime settings, copy `.env.example` to `.env` and edit it;
Compose reads the values as `${VAR:-default}` substitutions.

## Run locally with uv

The project pins Python 3.14 in `.python-version`, `pyproject.toml` and the
Docker image. Use the Docker path if your platform does not provide compatible
3.14 wheels.

On `cpu_branch`, `pyproject.toml` configures the PyTorch CPU wheel index. On
`rocm_branch`, it configures the ROCm nightly index
(`https://rocm.nightlies.amd.com/v2/gfx120X-all/`) and requires Linux x86_64
with `prerelease = "allow"`.

```bash
uv sync
uv run uvicorn main:app --host 0.0.0.0 --port 7997 --workers 1
```

In the Docker path on both new branches, dependencies are installed from
`requirements.txt`. The model is downloaded on first startup unless `MODEL_ID`
points at a local path. A single worker is intentional: the model is large, and
multiple workers would load multiple copies.

## Configuration

Defaults differ slightly between branches; the table lists the `rocm_branch`
defaults with the `cpu_branch` difference noted.

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_ID` | `BAAI/bge-m3` | Hugging Face model id or local model path |
| `DEVICE` | `cuda:0` (`cpu` on `cpu_branch`) | Device passed to `FlagEmbedding`; ROCm uses `cuda:*` device names |
| `USE_FP16` | `true` (`false` on `cpu_branch`) | Half precision; only useful on suitable accelerators |
| `MAX_LENGTH` | `1024` | Default token limit; requests may override within `8`–`8192` |
| `BATCH_SIZE` | `64` (`16` on `cpu_branch`) | Encode batch size inside the service |
| `HIP_VISIBLE_DEVICES` | `0` (ROCm only) | Selects the AMD GPU exposed to ROCm PyTorch |
| `HF_CACHE_DIR` | `~/.cache/huggingface` | Host cache directory mounted by Compose |

Docker exposes port `7997`. The service has no authentication or TLS and is
meant for a local or otherwise trusted network.

## Design notes

- **One endpoint, one model load.** Dense and sparse vectors come from the same
  encode call, avoiding duplicate tokenization when a client needs both.
- **Lifespan startup.** The model is constructed before the app starts serving;
  `models.clear()` releases it on shutdown.
- **Sync handler in FastAPI's threadpool.** `encode` is CPU/GPU-bound, so the
  endpoint is a normal `def` rather than `async def`; this keeps the event loop
  free without pretending the work is asynchronous.
- **No hidden persistence.** The service is stateless apart from the loaded
  model and the Hugging Face cache.
- **Branch-specific runtime.** `cpu_branch` and `rocm_branch` differ only in
  dependency sources, image/runtime defaults and container device setup; the
  application code and HTTP API are the same.

## Limitations

- No batching across concurrent requests, request queue or backpressure: each
  request is encoded on its own.
- No API key, rate limiting or input size limit beyond token `max_length`.
- Sparse indices are opaque model token ids. Store them as-is; do not try to
  decode them into words.
- `USE_FP16=true` is not useful on CPU and may fail on unsupported hardware.
- The ROCm branch targets gfx120X-class AMD GPUs (Radeon AI PRO R9700) and pins
  ROCm nightly wheels; other GPUs or ROCm versions may need dependency changes.
- No benchmark numbers are published. Latency depends heavily on device, batch
  size and sequence length.

## Related project

[localRAG](https://github.com/stepanko7/localRAG) uses this service for hybrid
BGE-M3 retrieval over local PDF/EPUB libraries, with Qdrant as the vector store
and OpenRouter for answer generation.

## License

MIT — see [LICENSE](LICENSE).
