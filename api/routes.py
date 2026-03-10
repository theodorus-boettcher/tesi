"""API route definitions for the inspection service."""

import base64
import io
import logging

import numpy as np
from fastapi import APIRouter, File, Query, Request, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image

from api.schemas import (
    ErrorResponse,
    HealthResponse,
    InspectResponse,
    ModelInfo,
    ModelsResponse,
)
from pipeline.inspector import InspectionResult, LowConfidenceError
from pipeline.model_manager import ModelNotFoundError

logger = logging.getLogger(__name__)

router = APIRouter()


def _mask_to_base64(mask: np.ndarray) -> str:
    """Convert a binary mask (H, W) uint8 to a base64-encoded PNG string."""
    img = Image.fromarray(mask * 255, mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _result_to_response(result: InspectionResult) -> InspectResponse:
    """Map an InspectionResult dataclass to the API response model."""
    return InspectResponse(
        category=result.category,
        confidence=result.confidence,
        has_defect=result.has_defect,
        defect_area_pct=result.defect_area_pct,
        mask_base64=_mask_to_base64(result.defect_mask),
    )


@router.post(
    "/inspect",
    response_model=InspectResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Low router confidence"},
        404: {"model": ErrorResponse, "description": "Model not found for category"},
        422: {"model": ErrorResponse, "description": "Invalid image"},
    },
)
async def inspect(
    request: Request,
    file: UploadFile = File(..., description="Image file to inspect"),
    category: str | None = Query(None, description="Category name (skip router if provided)"),
):
    """Upload an image and get defect classification + segmentation mask."""
    # Read and validate the image
    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        return JSONResponse(
            status_code=422,
            content=ErrorResponse(
                error="invalid_image",
                detail="Could not decode the uploaded file as an image.",
            ).model_dump(),
        )

    # Run inspection
    inspector = request.app.state.inspector
    try:
        result = inspector.inspect(image, category=category)
    except LowConfidenceError as e:
        return JSONResponse(
            status_code=400,
            content=ErrorResponse(
                error="low_confidence",
                detail=str(e),
            ).model_dump(),
        )
    except ModelNotFoundError as e:
        return JSONResponse(
            status_code=404,
            content=ErrorResponse(
                error="model_not_found",
                detail=str(e),
            ).model_dump(),
        )

    return _result_to_response(result)


@router.get("/health", response_model=HealthResponse)
async def health(request: Request):
    """Health check endpoint."""
    inspector = request.app.state.inspector
    return HealthResponse(
        status="ok",
        device=str(inspector.device),
        models_loaded=len(inspector.model_manager._cache),
    )


@router.get("/models", response_model=ModelsResponse)
async def models(request: Request):
    """List available segmentation models and their status."""
    inspector = request.app.state.inspector
    available = inspector.model_manager.list_available()
    return ModelsResponse(
        models={
            cat: ModelInfo(**info)
            for cat, info in available.items()
        },
    )
