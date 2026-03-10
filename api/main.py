"""FastAPI application factory and entrypoint."""

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import yaml
from fastapi import FastAPI

from api.routes import router
from pipeline.inspector import Inspector

logger = logging.getLogger(__name__)


def _load_pipeline_config(config_path: str) -> dict:
    """Load pipeline.yaml and transform it into the dict Inspector expects.

    pipeline.yaml structure:
        router:
            checkpoint: ...
            confidence_threshold: 0.8
        models:
            config_dir: configs
            max_cached: 3
            device: auto

    Inspector expects flat keys:
        router_checkpoint, confidence_threshold, config_dir, max_models, device
    """
    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    router_cfg = raw.get("router", {})
    models_cfg = raw.get("models", {})

    return {
        "router_checkpoint": router_cfg.get("checkpoint", "experiments/router/checkpoints/router_best.pth"),
        "confidence_threshold": router_cfg.get("confidence_threshold", 0.8),
        "config_dir": models_cfg.get("config_dir", "configs"),
        "max_models": models_cfg.get("max_cached", 3),
        "device": models_cfg.get("device", "auto"),
    }


def create_app(config_path: str | None = None) -> FastAPI:
    """Create and configure the FastAPI application.

    Args:
        config_path: Path to the pipeline YAML config file.

    Returns:
        Configured FastAPI app instance.
    """
    if config_path is None:
        config_path = os.environ.get("PIPELINE_CONFIG", "configs/pipeline.yaml")
    pipeline_config = _load_pipeline_config(config_path)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Startup: initialize Inspector
        logger.info("Initializing Inspector from %s", config_path)
        app.state.inspector = Inspector(pipeline_config)
        logger.info("Inspector ready on %s", app.state.inspector.device)
        yield
        # Shutdown: free GPU resources
        logger.info("Shutting down — unloading models")
        app.state.inspector.model_manager.unload_all()

    app = FastAPI(
        title="MVTec AD Defect Inspector",
        description="Upload an image to get defect classification and segmentation mask.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.include_router(router)

    return app


if __name__ == "__main__":
    import uvicorn

    config_path = os.environ.get("PIPELINE_CONFIG", "configs/pipeline.yaml")
    port = int(os.environ.get("PORT", "8000"))
    log_level = os.environ.get("LOG_LEVEL", "info")

    logging.basicConfig(level=getattr(logging, log_level.upper(), logging.INFO))
    app = create_app(config_path)
    uvicorn.run(app, host="0.0.0.0", port=port, log_level=log_level)
