# app/main.py
from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.ml.scorer import InsuranceScorer

MODEL_BUNDLE_DIR = Path(os.environ.get("MODEL_BUNDLE_DIR", "model_bundle"))
_scorer: InsuranceScorer | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _scorer
    _scorer = InsuranceScorer(MODEL_BUNDLE_DIR)
    yield
    _scorer = None


app = FastAPI(title="VITMO Insurance Inference API", lifespan=lifespan)


class SinglePredictResponse(BaseModel):
    model_name: str
    model_version: str
    threshold: float
    prediction: int
    probability: float


class BatchPredictRequest(BaseModel):
    records: list[dict[str, Any]] = Field(..., min_length=1, max_length=1000)


class BatchPredictResponse(BaseModel):
    model_name: str
    model_version: str
    threshold: float
    predictions: list[int]
    probabilities: list[float]


@app.get("/health")
def health() -> dict[str, Any]:
    if _scorer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {
        "status": "ok",
        "model_name": _scorer.model_name,
        "model_version": _scorer.model_version,
        "threshold": _scorer.threshold,
        "features": _scorer.features,
    }


@app.post("/predict", response_model=SinglePredictResponse)
def predict(record: dict[str, Any] = Body(...)) -> SinglePredictResponse:
    if _scorer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    try:
        probs, preds = _scorer.score([record])
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return SinglePredictResponse(
        model_name=_scorer.model_name,
        model_version=_scorer.model_version,
        threshold=_scorer.threshold,
        prediction=int(preds[0]),
        probability=float(probs[0]),
    )


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(payload: BatchPredictRequest) -> BatchPredictResponse:
    if _scorer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    try:
        probs, preds = _scorer.score(payload.records)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return BatchPredictResponse(
        model_name=_scorer.model_name,
        model_version=_scorer.model_version,
        threshold=_scorer.threshold,
        predictions=preds.tolist(),
        probabilities=probs.tolist(),
    )

