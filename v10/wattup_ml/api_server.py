"""Internal AI HTTP service with hot model reload.

Run: uvicorn wattup_ml.api_server:app --host 127.0.0.1 --port 8000
Model location: WATTUP_MODEL_REGISTRY (folder with CURRENT + models/) or WATTUP_MODEL_DIR (single model folder).
"""
from contextlib import asynccontextmanager
import hmac
import os
from pathlib import Path
import threading
import time
from typing import Annotated, Any

from fastapi import FastAPI, Header, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field

from wattup_ml.predictor import ArrivalPredictor
from wattup_ml.registry import Registry

_lock = threading.Lock()


def model_dir():
    if os.environ.get("WATTUP_MODEL_REGISTRY"):
        d = Registry(os.environ["WATTUP_MODEL_REGISTRY"]).current_dir()
        if d is None:
            raise RuntimeError("REGISTRY_HAS_NO_CURRENT_MODEL")
        return d
    return Path(os.environ.get("WATTUP_MODEL_DIR", Path(__file__).resolve().parent.parent / "registry" / "models"))


@asynccontextmanager
async def lifespan(app):
    app.state.predictor = ArrivalPredictor(model_dir())
    yield


app = FastAPI(title="WattUp arrival availability", version="10.0", lifespan=lifespan)


class Item(BaseModel):
    model_config = ConfigDict(extra="forbid")
    requestItemId: str = Field(min_length=1, max_length=100)
    stationId: str = Field(min_length=1, max_length=100)
    profile: str
    asOf: str
    etaSeconds: float = Field(ge=0, allow_inf_nan=False, strict=True)
    etaGeneratedAt: str | None = None
    roadDistanceM: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    features: dict[str, Any]


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    requestId: str = Field(min_length=1, max_length=100)
    requestAt: str
    featureVersion: str
    items: list[Item] = Field(min_length=1, max_length=10)


def authorize(authorization, x_internal_api_key):
    secret = os.environ.get("WATTUP_INTERNAL_API_KEY")
    if not secret:
        return
    token = x_internal_api_key if authorization is None else authorization.removeprefix("Bearer ")
    if authorization is not None and not authorization.startswith("Bearer "):
        raise HTTPException(401, "INVALID_INTERNAL_API_KEY")
    if not token or not hmac.compare_digest(secret.encode(), token.encode()):
        raise HTTPException(401, "INVALID_INTERNAL_API_KEY")


@app.get("/health/ready")
def ready():
    return {"ready": True, "status": "UP", **app.state.predictor.version()}


@app.post("/internal/v3/arrival-predictions/batch")
def predict(batch: Batch, response: Response, authorization: Annotated[str | None, Header()] = None,
            x_internal_api_key: Annotated[str | None, Header()] = None):
    authorize(authorization, x_internal_api_key)
    start = time.perf_counter_ns()
    try:
        result = app.state.predictor.predict_batch(batch.model_dump())
    except ValueError as e:
        raise HTTPException(422, str(e)) from None
    response.headers["X-AI-Handler-Ms"] = str(round((time.perf_counter_ns() - start) / 1e6, 3))
    return result


@app.post("/internal/admin/reload")
def reload(authorization: Annotated[str | None, Header()] = None):
    """Load the registry's CURRENT model; the old model keeps serving if loading fails."""
    if not os.environ.get("WATTUP_INTERNAL_API_KEY"):
        raise HTTPException(403, "RELOAD_REQUIRES_INTERNAL_API_KEY")
    authorize(authorization, None)
    with _lock:
        try:
            fresh = ArrivalPredictor(model_dir())
        except Exception as e:  # keep serving the previous model
            raise HTTPException(500, f"RELOAD_FAILED: {type(e).__name__}") from None
        app.state.predictor = fresh
    return {"reloaded": True, **fresh.version()}
