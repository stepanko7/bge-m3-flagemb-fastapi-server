import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from FlagEmbedding import BGEM3FlagModel
from pydantic import BaseModel, Field

MODEL_ID = os.getenv("MODEL_ID", "BAAI/bge-m3")
USE_FP16 = os.getenv("USE_FP16", "false").lower() == "true"
MAX_LENGTH = int(os.getenv("MAX_LENGTH", "1024"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "16"))

models: dict[str, BGEM3FlagModel] = {}

DEVICE = os.getenv("DEVICE", "cpu")

@asynccontextmanager
async def lifespan(app: FastAPI):
    models["bge-m3"] = BGEM3FlagModel(MODEL_ID,
                                      use_fp16=USE_FP16,
                                      devices=[DEVICE],
                                      )
    yield
    models.clear()


app = FastAPI(title="BGE-M3 Multi-Vector Service", lifespan=lifespan)


class EmbedRequest(BaseModel):
    input: list[str] = Field(..., min_length=1)
    return_dense: bool = True
    return_sparse: bool = True
    return_colbert: bool = False
    max_length: int = Field(default=MAX_LENGTH, ge=8, le=8192)


class SparseVector(BaseModel):
    indices: list[int]
    values: list[float]


class EmbeddingItem(BaseModel):
    index: int
    dense: list[float] | None = None
    sparse: SparseVector | None = None
    colbert: list[list[float]] | None = None


class EmbedResponse(BaseModel):
    model: str
    data: list[EmbeddingItem]


@app.get("/health")
def health():
    if "bge-m3" not in models:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    return {"status": "ok", "model": MODEL_ID}


@app.post("/embeddings", response_model=EmbedResponse)
def create_embeddings(req: EmbedRequest):
    if not (req.return_dense or req.return_sparse or req.return_colbert):
        raise HTTPException(
            status_code=400,
            detail="At least one of return_dense, return_sparse, or return_colbert must be True.",
        )

    model = models.get("bge-m3")
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    output = model.encode(
        req.input,
        batch_size=BATCH_SIZE,
        max_length=req.max_length,
        return_dense=req.return_dense,
        return_sparse=req.return_sparse,
        return_colbert_vecs=req.return_colbert,
    )

    items: list[EmbeddingItem] = []
    for idx in range(len(req.input)):
        dense_vec = (
            output["dense_vecs"][idx].tolist() if req.return_dense else None
        )

        sparse_vec = None
        if req.return_sparse:
            weights_dict = output["lexical_weights"][idx]
            sparse_vec = SparseVector(
                indices=[int(k) for k in weights_dict.keys()],
                values=[float(v) for v in weights_dict.values()],
            )

        colbert_vecs = (
            output["colbert_vecs"][idx].tolist() if req.return_colbert else None
        )

        items.append(
            EmbeddingItem(
                index=idx,
                dense=dense_vec,
                sparse=sparse_vec,
                colbert=colbert_vecs,
            )
        )

    return EmbedResponse(model=MODEL_ID, data=items)

