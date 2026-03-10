# Chapter 7 — API and Deployment

## 7.1 REST API

The inspection system is exposed as a REST API built with FastAPI [27], a modern Python web framework based on ASGI (Asynchronous Server Gateway Interface). FastAPI was chosen for three reasons. First, it generates interactive OpenAPI documentation automatically from Python type annotations; the `/docs` endpoint serves a Swagger UI that allows developers to test the API without writing any client code. Second, it supports asynchronous request handling natively — route handlers are declared as `async def` coroutines, allowing the event loop to process incoming connections while I/O operations (file reads, network, disk) are awaited, without blocking the thread. Third, its Pydantic-based request and response validation provides a clean schema contract: all input parameters and output fields are described as Pydantic models, and FastAPI enforces them automatically at the framework level rather than requiring manual validation code.

### 7.1.1 Application Factory and Lifespan Management

The application is created by `api/main.py` via a factory function `create_app(config_path)`. The factory accepts an optional path to `configs/pipeline.yaml`; if omitted, the path is read from the `PIPELINE_CONFIG` environment variable, and if that is also absent, it falls back to `configs/pipeline.yaml` relative to the working directory.

The factory loads and parses `pipeline.yaml`, translating the nested YAML structure (with `router`, `models`, and `inference` sections) into the flat dictionary that `Inspector.__init__()` expects. This translation is performed by `_load_pipeline_config()` and isolates the YAML schema from the Inspector API, so either can evolve independently.

The `Inspector` is initialised once at startup, not per request, using FastAPI's *lifespan* context manager — an `asynccontextmanager` function passed to the `FastAPI()` constructor:

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.inspector = Inspector(pipeline_config)   # startup
    yield
    app.state.inspector.model_manager.unload_all()     # shutdown
```

Code before the `yield` runs at startup, before Uvicorn begins accepting HTTP connections; code after the `yield` runs at shutdown, after the last request has been handled. This pattern ensures three things: (1) the router model and model registry are fully initialised before the first request arrives — there is no risk of a race condition where a request arrives before the `Inspector` is ready; (2) GPU memory is released cleanly on `SIGTERM` (e.g. during a container restart or `docker stop`), preventing stale CUDA contexts from accumulating on the host; (3) any initialisation error (missing router checkpoint, invalid config) fails fast at startup and prevents the service from starting in a broken state.

The `Inspector` is stored on `app.state` — FastAPI's per-application state store — and retrieved inside route handlers via `request.app.state.inspector`. This avoids global module-level variables and makes the dependency explicit, which is important for testability: tests can inject a mock `Inspector` by replacing `app.state.inspector` before issuing requests.

The application object itself is created at module import time by calling `create_app()`:

```python
# api/main.py (module level)
app = create_app()
```

Uvicorn imports this module and uses the resulting `app` object; the lifespan callback fires when Uvicorn starts the event loop.

### 7.1.2 Endpoints

The API exposes three endpoints.

---

**`POST /inspect`** is the primary endpoint. It accepts a multipart form upload and an optional query parameter:

```
POST /inspect?category=bottle
Content-Type: multipart/form-data
Body: file=<image bytes>
```

The route handler is declared `async def inspect(...)`. When the client uploads an image, Uvicorn passes the raw bytes to FastAPI's `UploadFile` object. The handler calls `await file.read()` to read the bytes into memory — an asynchronous I/O operation that yields the event loop during any buffering. The bytes are then decoded by Pillow via `Image.open(io.BytesIO(contents)).convert("RGB")`. The `.convert("RGB")` call normalises greyscale, palette (PNG-P), and RGBA images to a common 3-channel representation before passing them to the `Inspector`.

Image validation is performed by catching any exception raised by `Image.open()`. If the uploaded file cannot be decoded as an image (e.g. a non-image file was uploaded, or the image data is truncated), a 422 response is returned immediately, before any GPU resources are accessed.

Successful response (HTTP 200):

```json
{
    "category": "bottle",
    "confidence": 0.97,
    "has_defect": true,
    "defect_area_pct": 2.34,
    "mask_base64": "<base64-encoded PNG>"
}
```

The `mask_base64` field contains a base64-encoded greyscale PNG. The encoding is produced by the `_mask_to_base64()` helper:

```python
def _mask_to_base64(mask: np.ndarray) -> str:
    img = Image.fromarray(mask * 255, mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")
```

The binary mask (values 0 or 1) is scaled to 0/255, encoded as a greyscale PNG in memory (no disk I/O), and then base64-encoded to an ASCII string. PNG is chosen over JPEG because PNG is lossless — no artefacts are introduced near the mask boundaries — and because the image is binary (two distinct pixel values), which PNG's run-length-like compression handles very efficiently, keeping the encoded size small. Embedding the mask as base64 in the JSON body avoids the need for a separate binary response or a two-step call pattern (inspect + fetch mask), simplifying client integration.

Error responses follow a uniform schema `{"error": "<code>", "detail": "<message>"}`:

| HTTP code | Error code | Cause | Recommended client action |
|---|---|---|---|
| 400 | `low_confidence` | Router confidence < threshold | Re-submit with explicit `category` parameter |
| 404 | `model_not_found` | No trained model for the detected/specified category | Contact system administrator |
| 422 | `invalid_image` | Uploaded file could not be decoded as an image | Validate image format before upload |

The 400 vs 404 distinction is intentional: `low_confidence` is an input quality issue that the caller can resolve by providing the category explicitly, while `model_not_found` is a deployment issue that requires administrative action.

---

**`GET /health`** returns the service status and a snapshot of current resource usage:

```json
{
    "status": "ok",
    "device": "cuda:0",
    "models_loaded": 2
}
```

The `models_loaded` field reflects the current LRU cache occupancy, which gives a quick operational view of how many category models are warm. This endpoint is suitable for use as a Kubernetes liveness probe (if the service is up and the Inspector is initialised, it returns 200) or as a readiness probe (before any model is loaded, `models_loaded` is 0, which an orchestrator can use to route traffic only to warm instances). It does not require GPU computation and returns immediately.

---

**`GET /models`** returns the full model registry:

```json
{
    "models": {
        "bottle": {
            "model_type": "segformer",
            "checkpoint_path": "experiments/segformer_bottle/checkpoints/best_model.pth",
            "checkpoint_exists": true,
            "loaded": true
        },
        "cable": {
            "model_type": "segformer",
            "checkpoint_path": "experiments/segformer_cable/checkpoints/best_model.pth",
            "checkpoint_exists": false,
            "loaded": false
        },
        ...
    }
}
```

The `checkpoint_exists` field is particularly useful during staged deployment: as category models are trained and deployed, an operator can call `/models` to verify which checkpoints are available without needing to submit a test image for each category. The `loaded` field shows which models are currently in the LRU cache, useful for debugging latency spikes (a category whose model is not loaded will incur a cold-start on the next request).

### 7.1.3 Schema and Validation

All request parameters and response bodies are defined as Pydantic models in `api/schemas.py`. FastAPI uses these definitions for three purposes: (1) automatic JSON serialisation and deserialisation; (2) validation of response objects against the declared schema before they are sent to the client, catching bugs (e.g. a `None` value in a non-nullable field) at the boundary; (3) generation of the OpenAPI specification used to power the `/docs` Swagger UI.

The `InspectResponse` model, for example, declares `mask_base64: str` as a required field. If a code path returns an `InspectResponse` without setting `mask_base64`, FastAPI raises a server-side validation error (HTTP 500) rather than silently returning a response with a missing field. This fail-fast behaviour is preferable to a silent contract violation that would only manifest on the client.

### 7.1.4 OpenAPI Documentation

FastAPI generates an OpenAPI 3.0 specification from the route definitions and Pydantic schemas and serves it at `/openapi.json`. An interactive Swagger UI is available at `/docs`, and a ReDoc interface at `/redoc`. Both interfaces are served automatically and require no additional configuration.

The documentation includes full request/response schemas, example values, and error response schemas (populated from the `responses` argument on each route decorator). This is valuable both for internal development (a new team member can explore the API without reading source code) and for integration (client teams can generate strongly-typed client libraries directly from the OpenAPI spec using tools such as `openapi-generator`).

---

## 7.2 Docker Containerisation

The API service is packaged as a Docker image to ensure reproducible deployment across environments — development laptops, cloud VMs, and edge GPU appliances — with a single command.

### 7.2.1 Base Image

The Dockerfile starts from `pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime`. This base provides:

- PyTorch 2.1.0 with CUDA 12.1 support, pre-built and tested by the PyTorch team.
- cuDNN 8 for GPU-accelerated convolutions and attention operations.
- The `runtime` variant (not `devel`) is used, which omits the CUDA compiler (`nvcc`), headers, and static libraries. The `devel` image is only needed if building CUDA extensions from source. Choosing `runtime` keeps the base image at approximately 5.5 GB instead of over 10 GB for `devel`, which matters significantly for image pull times in CI/CD pipelines and container registries.

Using the official PyTorch image rather than a plain Ubuntu base avoids a common pitfall: manually assembling the correct combination of CUDA, cuDNN, and PyTorch versions requires precise version pinning and is error-prone. The official image provides a tested, working combination.

### 7.2.2 Dependency Installation

Two system libraries are installed via `apt-get` before Python packages:

```dockerfile
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
```

These libraries satisfy OpenCV's runtime requirements (`libGL.so.1` and `libglib-2.0.so.0`). OpenCV is a transitive dependency of Albumentations, which is used for augmentation in training. In the inference container, Albumentations is technically not needed (no augmentation is applied at inference time), but it is included in `requirements.txt` to keep the container environment consistent with the training environment. The `--no-install-recommends` flag and the cleanup of `/var/lib/apt/lists/*` minimise the layer size.

Python runtime dependencies are installed with `pip` in a single RUN layer to maximise Docker build cache reuse:

```dockerfile
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
```

The `--no-cache-dir` flag prevents `pip` from storing downloaded wheels in the layer, reducing image size. The `requirements.txt` is copied before the source code so that this layer is cached as long as `requirements.txt` is unchanged — a standard Docker optimisation that avoids re-downloading packages on every code change.

Development dependencies (pytest, Jupyter, benchmarking tools, fvcore) are intentionally excluded from the production container image. This reduces the image size and the attack surface: packages not present cannot have exploitable vulnerabilities.

### 7.2.3 Application Code Structure

The application code is copied into the `/app` directory inside the container:

```dockerfile
WORKDIR /app
COPY . /app
```

The working directory is set to `/app`, matching the paths used in `configs/pipeline.yaml` (which refers to `experiments/`, `configs/`, etc. as relative paths). The entire project directory is copied with `COPY . /app`, with unwanted files excluded by `.dockerignore`.

The `.dockerignore` file excludes:
- `mvtec_ad/` — the training dataset (~5 GB) is not needed at inference time.
- `experiments/` and `pretrained/` — model checkpoints are mounted as volumes (see Section 7.2.4), not baked into the image.
- `notebooks/` — Jupyter notebooks are not part of the runtime.
- `__pycache__/`, `*.pyc`, `.git/` — build artefacts and version control metadata.
- `*.egg-info/` — Python packaging metadata.

Excluding the dataset and checkpoints from the Docker context is critical for build performance: a `docker build` command that includes 5+ GB of model weights in the context would be extremely slow even if those files are ultimately excluded by a `COPY` instruction.

### 7.2.4 Model Volume Mount Strategy

Trained model checkpoints are **not baked into the Docker image**. This is a deliberate architectural decision with two motivations.

First, model files are large (each `best_model.pth` is on the order of 100–300 MB) and numerous (30 checkpoints for 15 categories × 2 model types). Baking them into the image would push its size to 5–10 GB, making it expensive to push, pull, and store in a registry. The image would also need to be rebuilt every time any checkpoint is updated, even if no code changed.

Second, separating model weights from code follows the principle that artefacts produced at different times and by different processes (code written by developers; models produced by training runs) should be managed independently. Checkpoints are produced by training jobs and stored in a model registry or shared filesystem; the inference service consumes them at runtime via mounts.

At construction time, the container image creates empty placeholder directories:

```dockerfile
RUN mkdir -p experiments pretrained
```

At runtime, the host machine's directories are bind-mounted into the container:

```yaml
# docker-compose.yml
volumes:
  - ./experiments:/app/experiments
  - ./pretrained:/app/pretrained
```

This means that re-training a model, running evaluation, and updating the checkpoint requires no Docker operation at all — the new `best_model.pth` file is written to the host's `experiments/` directory and the running container immediately has access to it (subject to cache eviction; a running container will continue to use the cached in-memory model until the next eviction cycle).

### 7.2.5 GPU Access

GPU access from within the container requires `nvidia-container-toolkit` to be installed on the Docker host. This toolkit intercepts container creation and injects the NVIDIA driver libraries and device files into the container's filesystem, making CUDA available without modifying the container image.

In `docker-compose.yml`, the GPU device reservation is specified using the Compose resource reservation syntax:

```yaml
deploy:
  resources:
    reservations:
      devices:
        - driver: nvidia
          count: 1
          capabilities: [gpu]
```

This exposes one GPU to the container. The `Inspector` detects CUDA availability at runtime via `torch.cuda.is_available()` and falls back to CPU if no GPU is accessible. CPU fallback is functional but slow: SegFormer-B2 inference on CPU may take several seconds per image compared to tens of milliseconds on a GPU, making it unsuitable for production but useful for development on machines without a GPU (e.g. a developer's laptop running Docker without GPU passthrough).

For systems with multiple GPUs, the specific device can be fixed by setting `CUDA_VISIBLE_DEVICES` in the Docker Compose environment:

```yaml
environment:
  CUDA_VISIBLE_DEVICES: "0"
```

This causes PyTorch to see only device 0, regardless of how many GPUs are physically present, and `torch.cuda.is_available()` returns `True` only if that device is accessible.

### 7.2.6 Configuration via Environment Variables

Three environment variables control service behaviour at runtime, with defaults set in the Dockerfile and overridable in `docker-compose.yml` or at `docker run` time:

| Variable | Default | Description |
|---|---|---|
| `PIPELINE_CONFIG` | `configs/pipeline.yaml` | Path to the pipeline configuration file |
| `PORT` | `8000` | TCP port on which Uvicorn listens |
| `LOG_LEVEL` | `info` | Uvicorn log level (`debug`, `info`, `warning`, `error`) |

This separation of configuration from code follows the twelve-factor app methodology: the same container image can be deployed in development (with `LOG_LEVEL=debug` and a low `confidence_threshold` set in the mounted config), staging, and production without any code change or image rebuild.

### 7.2.7 Service Startup and ASGI Concurrency

The container entrypoint launches the Uvicorn ASGI server:

```dockerfile
CMD uvicorn api.main:app --host 0.0.0.0 --port ${PORT} --log-level ${LOG_LEVEL}
```

Uvicorn runs a single-process, single-worker event loop by default. This is intentional for GPU inference. Multi-worker Uvicorn (using the `--workers N` flag) forks N independent Python processes, each with its own `Inspector` instance and its own GPU model copies. With 30 possible checkpoints each occupying up to 300 MB, loading multiple full model sets simultaneously would consume prohibitive GPU memory. A single-worker design ensures that the LRU cache is shared across all requests, and that at most `max_cached` models are resident in GPU memory at any time.

The ASGI event loop does handle concurrent connections efficiently: while one request is waiting for I/O (e.g. reading the uploaded image from the socket), the event loop can handle another connection's I/O. However, the GPU forward pass (`model(pixel_values)`) is a CPU-side blocking call that drives a CUDA kernel, not a native async operation. During the forward pass, the event loop is blocked and no other requests can make progress. For throughput scaling, the recommended approach is to deploy multiple container replicas behind a load balancer (e.g. NGINX or a Kubernetes Service), each running a single-worker Uvicorn process on a dedicated GPU. This horizontal scaling approach preserves the per-replica memory efficiency of the LRU cache while distributing load across multiple GPUs.

### 7.2.8 Operational Considerations

**Restart policy.** In `docker-compose.yml`, the service is configured with `restart: unless-stopped`, ensuring that the container is automatically restarted by the Docker daemon if it exits unexpectedly (e.g. due to an unhandled exception or an OOM kill). The lifespan manager's shutdown hook runs before exit, so GPU memory is released cleanly even on graceful shutdown triggered by `docker stop`.

**Logging.** The service uses Python's standard `logging` module throughout (`logging.getLogger(__name__)` in each module). Uvicorn also emits access logs for each HTTP request. Log level is controlled by the `LOG_LEVEL` environment variable. In container deployments, logs are written to stdout/stderr and collected by the container runtime (Docker daemon, Kubernetes log driver) for aggregation in a centralised logging system.

**Health check integration.** The `GET /health` endpoint can be registered as a Docker health check in the Compose file:

```yaml
healthcheck:
  test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
  interval: 30s
  timeout: 10s
  retries: 3
```

This causes Docker to periodically poll the health endpoint and mark the container as unhealthy if it fails to respond. An unhealthy container is flagged in `docker ps` output and can trigger automatic restart or traffic rerouting in an orchestrated environment.

---

## 7.3 Security and Production Hardening

The current implementation is designed for a trusted internal deployment — a service accessed within a factory's local network or a development environment. Exposing it beyond a trusted boundary requires additional hardening measures, which are described here as explicit design decisions (rather than oversights) so that a future deployment can address them systematically.

### 7.3.1 Authentication and Authorisation

The API has no built-in authentication. Any client that can reach the service's IP address and port can submit an unlimited number of inspection requests. In a production deployment accessible over a network, this can be addressed at two levels:

- **Application-level:** FastAPI supports OAuth2 and API-key authentication via its dependency injection system. An API key check can be added as a FastAPI `Depends()` dependency on the `/inspect` route, requiring clients to include a `Authorization: Bearer <key>` header. This change is isolated to the route handlers and does not affect the `Inspector` or `ModelManager`.
- **Infrastructure-level:** Placing an NGINX reverse proxy or an API gateway (e.g. AWS API Gateway, Kong) in front of the container is the recommended approach for production. The proxy handles TLS termination (HTTPS), authentication, and rate limiting, while the Uvicorn service remains a plain HTTP backend accessible only from the proxy.

### 7.3.2 Input Validation and Resource Limits

The `/inspect` endpoint accepts arbitrary image uploads. Two resource risks arise:

**Large images.** A client could upload a very large image (e.g. a 100 MP raw industrial scan), causing the PIL decode and the preprocessing resize to consume substantial CPU memory and time before the GPU is even involved. FastAPI does not enforce upload size limits by default. A practical mitigation is to add a maximum file size check immediately after `await file.read()`:

```python
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB
if len(contents) > MAX_UPLOAD_BYTES:
    return JSONResponse(status_code=413, content={"error": "file_too_large", ...})
```

**Decompression bombs.** A maliciously crafted PNG can be very small as a compressed file but expand to gigabytes when decoded. Pillow partially mitigates this by raising a `DecompressionBombWarning` (or error, depending on configuration) when a decoded image exceeds 178 million pixels. This limit can be lowered explicitly:

```python
from PIL import Image
Image.MAX_IMAGE_PIXELS = 50_000_000  # ~50 MP
```

Both checks are straightforward additions to the `/inspect` handler and are standard practice for any service that accepts image uploads from untrusted clients.

### 7.3.3 GPU Resource Exhaustion

Each inference request occupies the GPU for the duration of the forward pass. Because the event loop is blocked during GPU computation (Section 7.2.7), a burst of concurrent requests does not result in parallel GPU usage — they are serialised. However, a high sustained request rate can saturate the GPU indefinitely, degrading latency for all clients.

Rate limiting at the NGINX or API gateway level is the standard mitigation. For a single-GPU system, a practical rate limit is derived from the model's latency: if SegFormer-B2 takes 40 ms per image, the GPU can process at most approximately 25 images per second; limiting incoming requests to 20 per second per client provides headroom for inference latency spikes without queuing them indefinitely.

### 7.3.4 Dockerfile Layer Ordering

The Dockerfile is structured to maximise build cache reuse during iterative development:

```dockerfile
# Layer 1: base image (changes rarely)
FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime

# Layer 2: system packages (changes rarely)
RUN apt-get install ...

# Layer 3: Python dependencies (changes when requirements.txt changes)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Layer 4: application code (changes frequently)
COPY . /app
```

Because Docker caches layers by their content hash, layers 1–3 are reused unchanged on every `docker build` triggered by a code edit. Only layer 4 is rebuilt, which takes seconds. If the dependency installation were placed after the code copy, every code change would invalidate the pip install layer, requiring a full re-download of all packages — a multi-minute operation on a slow network.

The total image size is approximately 6–7 GB: the PyTorch base contributes ~5.5 GB, and the Python package layer (transformers, albumentations, FastAPI, and dependencies) adds ~1–1.5 GB. This is large by web service standards but typical for GPU-enabled deep learning containers. Alternatives such as building on a minimal CUDA runtime and installing only PyTorch (without the full Conda environment in the official image) can reduce this to ~4 GB, at the cost of a more complex Dockerfile.
