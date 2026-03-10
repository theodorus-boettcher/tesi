"""Pydantic request/response models for the inspection API."""

from pydantic import BaseModel


class InspectResponse(BaseModel):
    category: str
    confidence: float
    has_defect: bool
    defect_area_pct: float
    mask_base64: str  # base64-encoded PNG of the binary mask


class ModelInfo(BaseModel):
    model_type: str
    checkpoint_path: str
    checkpoint_exists: bool
    loaded: bool


class ModelsResponse(BaseModel):
    models: dict[str, ModelInfo]


class HealthResponse(BaseModel):
    status: str  # "ok"
    device: str
    models_loaded: int


class ErrorResponse(BaseModel):
    error: str
    detail: str
