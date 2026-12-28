"""uvicorn api.app:app   (MODEL=baseline|bilstm|transformer, THRESHOLD=0.0)"""
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

from intent.data import LABELS
from intent.models import get_model

MODEL = os.getenv("MODEL", "baseline")
THRESHOLD = float(os.getenv("THRESHOLD", "0.0"))
state = {}


def route_prediction(probs, threshold: float) -> dict:
    """Return 'handoff' when confidence is below threshold; never relabel as out_of_scope."""
    row = probs[0]
    confidence = float(row.max())
    predicted = LABELS[int(row.argmax())]
    if confidence < threshold:
        return {"intent": "handoff", "predicted_intent": predicted,
                "handoff": True, "confidence": round(confidence, 4)}
    return {"intent": predicted, "predicted_intent": predicted,
            "handoff": False, "confidence": round(confidence, 4)}


@asynccontextmanager
async def lifespan(app):
    state["predict"] = get_model(MODEL).load(Path(os.getenv("ARTIFACTS_DIR", "artifacts")) / MODEL)
    yield


app = FastAPI(title="Banglish Intent Classifier", lifespan=lifespan)


class Query(BaseModel):
    text: str = Field(min_length=1, max_length=500)


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL}


@app.post("/predict")
def predict(query: Query):
    probs = state["predict"]([query.text])
    return route_prediction(probs, THRESHOLD)
