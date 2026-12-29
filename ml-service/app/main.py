import logging
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from time import monotonic
from typing import Annotated, Literal

import torch
from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from ml.extract_landmarks import FEATURE_SIZE
from ml.model import POOLED
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .inference import LABELS, Prediction, Predictor

logger = logging.getLogger("uvicorn.error")
Number = Annotated[float, Field(ge=-1e6, le=1e6)]
Frame = Annotated[list[Number], Field(min_length=FEATURE_SIZE, max_length=FEATURE_SIZE)]


class Clip(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    vocab_version: Literal["v1"]
    frames: list[Frame] = Field(min_length=8, max_length=90)

    @field_validator("frames")
    @classmethod
    def check_hands(cls, frames: list[list[float]]) -> list[list[float]]:
        for row in frames:
            for flag in (63, 127):
                if row[flag] not in (0, 1) or (not row[flag] and any(row[flag - 63 : flag])):
                    raise ValueError("Invalid hand block")
        return frames


def error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"error": code, "message": message}, status_code=status)


def create_app(path: Path = POOLED, limit: int = 60) -> FastAPI:
    predictor: Predictor | None = None

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        nonlocal predictor
        torch.set_num_threads(1)
        try:
            predictor = Predictor.load(path)
            logger.info("Loaded %s", predictor.version)
        except Exception as exc:
            # Malformed checkpoints can raise a range of deserialization errors.
            logger.warning("Model unavailable (%s)", type(exc).__name__)
        yield
        predictor = None

    api = FastAPI(title="SignBridge ML Service", lifespan=lifespan)
    counts: Counter[str] = Counter()
    window = monotonic()

    @api.middleware("http")
    async def guard(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        nonlocal window
        if request.method == "POST" and request.url.path == "/v1/predict":
            now = monotonic()
            if now - window >= 60:
                counts.clear()
                window = now
            host = request.client.host if request.client else "unknown"
            counts[host] += 1
            if counts[host] > limit:
                return error(429, "rate_limited", "Too many predictions. Retry in one minute.")
            length = request.headers.get("content-length", "")
            if not length.isdecimal() or "transfer-encoding" in request.headers:
                return error(411, "length_required", "Send a fixed-length JSON request.")
            if len(length) > 6 or int(length) > 524288:
                return error(413, "body_too_large", "Maximum body size is 512 KiB.")
            if (
                request.headers.get("content-type", "").split(";")[0].strip().lower()
                != "application/json"
            ):
                return error(415, "invalid_media_type", "Send application/json.")
        return await call_next(request)

    @api.exception_handler(RequestValidationError)
    async def invalid(_: Request, exc: RequestValidationError) -> JSONResponse:
        return error(422, "invalid_input", "Expected v1 and 8 to 90 valid 149-value frames.")

    @api.get("/v1/health")
    def health() -> dict[str, str | bool | None]:
        return dict(
            service="ml-service",
            status="ok" if predictor else "degraded",
            model_loaded=predictor is not None,
            model_version=predictor.version if predictor else None,
        )

    @api.get("/v1/vocab")
    def vocab() -> dict[str, str | list[str]]:
        return {"vocab_version": "v1", "labels": LABELS}

    @api.post("/v1/predict", response_model=Prediction)
    def predict(clip: Clip) -> Prediction | JSONResponse:
        if predictor is None:
            return error(503, "model_not_loaded", "Pooled model unavailable.")
        try:
            result = predictor.predict(clip.frames)
        except Exception as exc:
            logger.error("Prediction failed (%s)", type(exc).__name__)
            return error(500, "inference_failed", "Could not process clip.")
        logger.info("Prediction completed in %.2f ms", result.latency_ms)
        return result

    return api


app = create_app()
