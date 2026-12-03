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

Prerequisites: Docker with Compose v2 and room for the model weights.

```bash
git clone https://github.com/stepanko7/bge-m3-flagemb-fastapi-server.git
cd bge-m3-flagemb-fastapi-server

docker compose -f docker-compose.bge-m3.yml up -d --build
docker compose -f docker-compose.bge-m3.yml logs -f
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

```bash
uv sync
uv run uvicorn main:app --host 0.0.0.0 --port 7997 --workers 1
```

The model is downloaded on first startup unless `MODEL_ID` points at a local
path. A single worker is intentional: the model is large, and multiple workers
would load multiple copies.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_ID` | `BAAI/bge-m3` | Hugging Face model id or local model path |
| `DEVICE` | `cpu` | Device passed to `FlagEmbedding` (for example `cpu` or `cuda:0`) |
| `USE_FP16` | `false` | Half precision; only useful on suitable accelerators |
| `MAX_LENGTH` | `1024` | Default token limit; requests may override within `8`–`8192` |
| `BATCH_SIZE` | `16` | Encode batch size inside the service |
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

## Limitations

- No batching across concurrent requests, request queue or backpressure: each
  request is encoded on its own.
- No API key, rate limiting or input size limit beyond token `max_length`.
- Sparse indices are opaque model token ids. Store them as-is; do not try to
  decode them into words.
- `USE_FP16=true` is not useful on CPU and may fail on unsupported hardware.
- No benchmark numbers are published. Latency depends heavily on device, batch
  size and sequence length.

## Related project

[localRAG](https://github.com/stepanko7/localRAG) uses this service for hybrid
BGE-M3 retrieval over local PDF/EPUB libraries, with Qdrant as the vector store
and OpenRouter for answer generation.

## License

MIT — see [LICENSE](LICENSE).
