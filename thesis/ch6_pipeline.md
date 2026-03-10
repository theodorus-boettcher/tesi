# Chapter 6 — Inference Pipeline

## 6.1 Architecture Overview

The inference pipeline translates the trained segmentation models into a reusable, production-oriented inspection system. Rather than exposing individual model weights directly, the system is structured as a three-layer stack:

```
Input image
      │
      ▼
┌─────────────┐
│   Router    │  — MobileNetV3-Small, 15-class category classifier
└─────┬───────┘
      │  (category, confidence)
      ▼
┌─────────────────┐
│  ModelManager   │  — lazy loading + LRU cache
└─────┬───────────┘
      │  (loaded segmentation model)
      ▼
┌─────────────────┐
│   Inspector     │  — preprocessing, forward pass, post-processing
└─────┬───────────┘
      │
      ▼
InspectionResult
```

The **Router** identifies which of the 15 MVTec AD product categories the input image belongs to. If the caller already knows the category (e.g. from a fixed production line), the router step is bypassed.

The **ModelManager** maintains a pool of lazily loaded segmentation models. Because loading a model from disk and moving it to GPU takes on the order of seconds, models are cached in memory after their first load and evicted only when the cache is full using a least-recently-used (LRU) policy.

The **Inspector** is the top-level orchestrator. It holds references to both the router and the model manager, applies all preprocessing and post-processing, and returns a structured `InspectionResult` dataclass.

### 6.1.1 Module Structure

The pipeline spans two packages, reflecting the conceptual separation between routing (classifying what product is being inspected) and segmentation (localising defects within it):

```
router/
    classifier.py   — MVTecRouter class and MVTEC_CATEGORIES constant
    dataset.py      — MVTecClassificationDataset for router training
    train_router.py — standalone training script for the router

pipeline/
    model_manager.py — ModelManager, ModelNotFoundError
    inspector.py     — Inspector, InspectionResult, LowConfidenceError
```

All runtime configuration is centralised in `configs/pipeline.yaml`, which has three sections:

```yaml
router:
  checkpoint: experiments/router/checkpoints/router_best.pth
  confidence_threshold: 0.8

models:
  config_dir: configs
  max_cached: 3
  device: auto        # auto = cuda if available else cpu

inference:
  target_size: [512, 512]
```

The `router` section specifies where the trained router checkpoint is located and the minimum confidence required before the pipeline commits to a category. The `models` section controls where per-category config files are scanned, how many models are held in GPU memory simultaneously, and which device to use. The `inference` section specifies the default spatial resolution; the actual target size for each category is overridden by the per-category model config if it specifies a `data.target_size` field.

---

## 6.2 Category Router

The router (`router/classifier.py`) is a MobileNetV3-Small [26] classifier fine-tuned on the normal (defect-free) images from the MVTec AD training sets. Its purpose is to determine which category-specific segmentation model to invoke.

### 6.2.1 Architecture and Rationale

MobileNetV3-Small is a depthwise-separable convolutional network designed for mobile inference. Its key building blocks are inverted residual layers with linear bottlenecks, hard-swish activations (a hardware-efficient approximation of swish), and squeeze-and-excitation (SE) modules that recalibrate channel-wise feature responses with a minimal parameter overhead. The network ends with a two-stage classifier head: a pointwise convolution to 576 channels, an SE module, an adaptive average pool, and a final linear layer.

For the routing task, only the final `nn.Linear` layer is replaced: the default output dimension is changed from ImageNet's 1000 classes to 15 (one per MVTec category). All upstream parameters are initialised from ImageNet-pretrained weights and fine-tuned end-to-end.

MobileNetV3-Small was chosen over a larger classifier for two reasons. First, the routing task is comparatively easy: the 15 MVTec categories are visually very distinct (a carpet, a bottle, and a transistor are unlikely to be confused), and a lightweight model with strong ImageNet pre-training is sufficient to achieve near-perfect accuracy. Second, the router runs on every request before the segmentation model, so its latency contributes directly to the total system latency. MobileNetV3-Small has approximately 2.5 million parameters and processes a $224 \times 224$ image in under 5 ms on a modern GPU, a negligible overhead relative to the segmentation model's inference time.

The complete `MVTecRouter` class is defined as:

```python
class MVTecRouter(nn.Module):
    def __init__(self, num_classes: int = 15, pretrained: bool = True):
        super().__init__()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        self.backbone = mobilenet_v3_small(weights=weights)
        self.backbone.classifier[-1] = nn.Linear(1024, num_classes)

        self.preprocess = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
```

The preprocessing pipeline (resize shorter edge to 256, centre-crop to $224 \times 224$, ImageNet normalisation) is embedded inside the `MVTecRouter` class itself rather than in the training script or the `Inspector`. This co-location ensures that the exact same preprocessing is used during both training and inference, eliminating the risk of a train-inference preprocessing mismatch — a common source of silent accuracy degradation.

### 6.2.2 Training

The router is trained by `router/train_router.py` using `configs/router.yaml`. The training data consists exclusively of the `train/good/` images from all 15 categories, labelled by category index. No defective images are used, because the router is not expected to handle defective inputs differently from normal ones: its role is category identification, not defect detection.

Training uses AdamW with a cosine annealing learning rate schedule, consistent with the segmentation training setup. Because the classification task is substantially simpler than segmentation, the router converges quickly (typically within 20 epochs) and achieves high accuracy (>95% top-1 accuracy on a held-out split of `train/good/` images) without extensive hyperparameter tuning. Class imbalance across categories is mild in this dataset (category sizes range from 209 to 391 training images), so no reweighting is necessary.

### 6.2.3 Prediction and Confidence Thresholding

At inference time, `MVTecRouter.predict()` applies softmax to the logits of a single image and returns the argmax class together with its probability:

```python
probs = torch.softmax(logits, dim=1)
conf, idx = probs.max(dim=1)
return idx.item(), conf.item(), MVTEC_CATEGORIES[idx.item()]
```

The `Inspector` applies a **confidence threshold** (default: 0.80, configurable via `pipeline.yaml`) before proceeding. If the router's predicted probability is below this threshold, a `LowConfidenceError` is raised. This guard prevents the pipeline from committing to a category and loading the wrong segmentation model when the input image is ambiguous or out-of-distribution.

The threshold of 0.80 is a pragmatic choice. Because the 15 MVTec categories are visually distinct, a well-trained router should produce softmax probabilities close to 1.0 for in-distribution inputs. A confidence below 0.80 therefore likely indicates that the input is not a standard MVTec product image — perhaps an image from a different product line, a badly cropped image, or a non-product photograph — and rejecting it is preferable to routing it incorrectly and running the wrong segmentation model.

When the API caller provides an explicit `category` parameter in the request, the router is bypassed entirely and confidence is set to 1.0.

---

## 6.3 Model Manager

The `ModelManager` class (`pipeline/model_manager.py`) decouples model loading from model usage. It implements two key mechanisms: **model discovery** and **LRU caching**.

### 6.3.1 Model Discovery

At construction time, `ModelManager` scans the `configs/` directory for per-category configuration files matching the glob patterns `*_segformer.yaml` and `*_hrnet_ocr.yaml`. For each matched file, it extracts the category name (e.g. `bottle_segformer.yaml` → `bottle`) and derives the expected checkpoint path from the config's `experiment` section:

```
experiments/<experiment_name>/checkpoints/best_model.pth
```

The full discovery logic processes SegFormer configs first, then HRNet+OCR configs. If both exist for the same category, the SegFormer config is registered and the HRNet+OCR config is silently skipped — SegFormer is the deployment default. This priority scheme allows the operator to switch the deployed model for any category simply by renaming or removing the corresponding config file, without any code change.

The resulting registry is a dictionary mapping each category to a record containing the model type, config path, full parsed config dict, and expected checkpoint path. At startup, the registry is logged at INFO level, listing all discovered categories. Configs that fail to parse (malformed YAML) emit a WARNING and are skipped rather than failing the entire startup.

### 6.3.2 Model Construction

When a model must be loaded, `ModelManager._build_model(model_config)` constructs the appropriate wrapper class from the configuration:

```python
if model_type == "segformer":
    return SegFormerWrapper(variant=variant, num_classes=num_classes, pretrained=False)
elif model_type in ("hrnet_ocr", "hrnet-ocr"):
    return HRNetOCRWrapper(
        variant=variant, num_classes=num_classes, pretrained=False,
        ocr_mid_channels=model_config.get("ocr_mid_channels", 512),
        ocr_key_channels=model_config.get("ocr_key_channels", 256),
    )
```

Both `SegFormerWrapper` and `HRNetOCRWrapper` extend a common `BaseSegmentationModel` abstract class that defines the `forward()` and `get_predictions()` interface. The `get_predictions(logits, original_hw)` method upsamples the logits to the original image resolution using bilinear interpolation and applies argmax to produce a binary mask. This method encapsulates the model-specific output shape differences (SegFormer produces a `[B, C, H/4, W/4]` logit tensor from its MLP decoder; HRNet+OCR produces an `[B, C, H, W]` tensor at full resolution), ensuring that the `Inspector` interacts with a uniform interface regardless of which model is loaded.

The `pretrained=False` flag means that the wrappers do not attempt to download pre-trained encoder weights at load time. The checkpoint loaded from disk contains the complete model state (encoder + decoder + OCR modules), so pre-training initialisation is irrelevant during inference.

### 6.3.3 Lazy Loading

Models are not loaded at startup. The first call to `get_model(category)` triggers:

1. **Cache lookup.** If the category is already in the LRU cache, its entry is moved to the end of the `OrderedDict` (marking it as most recently used) and the cached model is returned immediately.
2. **Registry check.** If the category is not in the registry, a `ModelNotFoundError` is raised with a message listing the available categories — actionable feedback for the caller.
3. **Checkpoint existence check.** If the checkpoint path derived from the config does not exist on disk, a `ModelNotFoundError` is raised with the missing path. This is a deployment error (the model was not trained or not copied to the expected location) that should surface immediately rather than failing later with a less informative error.
4. **Cache eviction.** If the cache is at capacity (`max_cached = 3` by default), the least-recently-used entry is evicted: it is popped from the front of the `OrderedDict`, its model's parameters are moved to CPU (`model.cpu()`), and the Python object is deleted. Moving to CPU before deletion is necessary on CUDA systems because PyTorch does not immediately release CUDA memory when an object's reference count drops to zero; explicitly calling `.cpu()` transfers the tensors off the device, making the CUDA memory available to the next model.
5. **Model build and load.** The model architecture is constructed from config and the checkpoint weights are loaded via `torch.load(..., map_location=self.device)`. The `map_location` argument ensures that checkpoints saved on a GPU (e.g. an A100 in Colab) load correctly on any device, including CPU-only machines.
6. **Finalisation.** The model is moved to the target device, set to `eval()` mode (disabling dropout and batch normalisation training behaviour), and inserted at the end of the cache.

The lazy loading strategy has a clear cost: the first request for a new category incurs a cold-start latency of several seconds for checkpoint I/O and GPU tensor transfer. For a production deployment on a fixed production line (where the same category is inspected repeatedly), this cold-start occurs at most once. For a multi-category deployment where requests arrive in unpredictable category sequences, the LRU policy ensures that the most recently active categories remain warm.

### 6.3.4 LRU Cache Implementation

The LRU cache is implemented using Python's `collections.OrderedDict`, which preserves insertion order and supports O(1) `move_to_end` and `popitem` operations. The invariant is: the most recently accessed or inserted entry is at the back; the least recently used entry is at the front. On a cache hit, `move_to_end(category)` restores this invariant in O(1). On a cache miss that requires eviction, `popitem(last=False)` removes the front entry in O(1).

The default cache capacity of 3 models is calibrated for an NVIDIA A100 80 GB GPU. In `eval()` mode, SegFormer-B2 occupies approximately 100–120 MB of GPU memory (27 M parameters × 4 bytes × safety overhead), and HRNet-W48+OCR occupies approximately 250–270 MB. Three concurrently cached models therefore consume under 1 GB, a negligible fraction of the A100's memory. On deployment hardware with less VRAM (e.g. an NVIDIA T4 with 16 GB), `max_cached` can be reduced to 1 or 2 via `pipeline.yaml` without code changes.

### 6.3.5 Shutdown and Cleanup

The `ModelManager.unload_all()` method is called during service shutdown (via the FastAPI lifespan manager). It iterates over all cached models, moves them to CPU, deletes them, clears the cache dict, and explicitly calls `torch.cuda.empty_cache()`. Explicit cache clearing is important for CUDA because PyTorch maintains an internal memory allocator that retains freed blocks for reuse; calling `empty_cache()` returns these blocks to the OS, ensuring a clean shutdown with no leaked GPU memory. This matters particularly in container environments where the GPU is shared across service restarts.

### 6.3.6 Error Handling

Two custom exceptions are used throughout the pipeline:

- `ModelNotFoundError` (in `model_manager.py`): a deployment-level error indicating that the required model is not available. Callers should not retry; the fix is to train or deploy the missing checkpoint.
- `LowConfidenceError` (in `inspector.py`): an input-quality error indicating that the router cannot confidently identify the product category. The appropriate response is to reject the request and ask the caller to provide an explicit category, or to inspect the image manually.

These exception types are distinct from Python's built-in `ValueError` or `FileNotFoundError` so that the API layer can catch them specifically and map each to the appropriate HTTP status code (Section 7.1.2).

---

## 6.4 Inspector

The `Inspector` class (`pipeline/inspector.py`) is the top-level entry point for the pipeline. It is initialised once at application startup and then called for each incoming inspection request.

### 6.4.1 Initialisation

During `__init__`, the Inspector receives a configuration dictionary (populated by the API layer from `pipeline.yaml`) and performs the following steps:

1. **Device selection.** The `device` key may be `"auto"`, `"cuda"`, or `"cpu"`. With `"auto"`, the Inspector calls `torch.cuda.is_available()` and selects CUDA if a GPU is present. All subsequent tensor operations use this device.
2. **Router loading.** The `MVTecRouter` is instantiated with `pretrained=False` (no ImageNet download) and the saved checkpoint is loaded. The `checkpoint["model_state_dict"]` key is used for consistency with the segmentation checkpoint format. The router is moved to the target device and set to `eval()`.
3. **ModelManager instantiation.** A `ModelManager` is created with the configured `config_dir` and `max_models`. The constructor triggers the config directory scan and populates the model registry.
4. **Normalisation transform.** A `torchvision.transforms.Normalize` instance with ImageNet statistics (mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`) is created once and stored. This transform is applied to every image before segmentation inference, matching the normalisation used during training.

### 6.4.2 Preprocessing

The `_preprocess(image, target_size)` method performs the segmentation-specific preprocessing:

1. `image.convert("RGB")` — ensures that greyscale images (grid, screw) are converted to a 3-channel tensor, matching the 3-channel input expected by both architectures. This replicates the greyscale channel three times.
2. `image.resize((W, H), Image.BILINEAR)` — resizes the image to the training resolution using bilinear interpolation. PIL uses `(width, height)` ordering, while the config stores `[H, W]`; the `_preprocess` method applies the reversal (`target_size[1], target_size[0]`).
3. `transforms.functional.to_tensor(image)` — converts the PIL image to a float32 tensor of shape `[3, H, W]` with values in `[0, 1]`.
4. `self._normalize(tensor)` — subtracts the ImageNet mean and divides by the ImageNet standard deviation channel-wise.
5. `tensor.unsqueeze(0)` — adds the batch dimension to produce shape `[1, 3, H, W]`.

The target size is read from the per-category model config (`data.target_size`), falling back to the global `inference.target_size` of `[512, 512]`. This allows categories trained at different resolutions (e.g. a high-resolution category trained at `[640, 640]`) to be handled correctly without changes to the `Inspector`.

### 6.4.3 Inference Flow

The `inspect(image, category=None)` method executes the full pipeline under a `@torch.no_grad()` decorator, which disables gradient computation globally for the duration of the call, reducing memory consumption and eliminating computation that is irrelevant at inference time:

1. **Classification.** If `category` is `None`, `router.predict(image)` is called. The router applies its own preprocessing (resize to 256, centre-crop to 224, ImageNet normalisation) and returns `(index, confidence, category_name)`. The router's preprocessing is separate from the segmentation preprocessing because the router was trained on $224 \times 224$ crops and its spatial context requirements differ from those of the segmentation model.
2. **Confidence check.** If `confidence < self.confidence_threshold`, `LowConfidenceError` is raised immediately, before any segmentation model is loaded.
3. **Model retrieval.** `model_manager.get_model(category)` returns the cached or freshly loaded segmentation model.
4. **Segmentation preprocessing.** `_preprocess(image, target_size)` is called. The original image (not the router's resized crop) is used as input, so full spatial resolution information is passed to the segmentation model.
5. **Forward pass.** `model(pixel_values)` is called with a batch of 1. Both model wrappers return either a tensor or a dict; the `Inspector` handles both cases by extracting the `"logits"` key when the output is a dict.
6. **Post-processing.** `model.get_predictions(logits, original_hw)` upsamples the logits to the original image dimensions and applies argmax. The original size is stored at the start of `inspect()` as `image.size` (PIL returns `(width, height)`) and converted to `(height, width)` before being passed to `get_predictions`.
7. **Statistics.** Defect pixel count and area percentage are computed on the resulting binary mask.
8. **Return.** An `InspectionResult` dataclass is returned.

```python
@dataclass
class InspectionResult:
    category: str          # detected or provided category
    confidence: float      # router confidence (1.0 if category was provided)
    defect_mask: np.ndarray  # [H, W] uint8, 0=background, 1=defect
    defect_area_pct: float   # defective pixels as % of total image area
    has_defect: bool         # True if any defect pixel is predicted
```

The `defect_mask` is returned at the original image resolution, not at the $512 \times 512$ inference resolution, so the caller always receives a mask that aligns pixel-for-pixel with the submitted image. This is important when the API response's mask is overlaid on the original image in a client application.

### 6.4.4 Concurrency Considerations

The `Inspector` is not thread-safe by construction: a single GPU device is shared, and PyTorch's CUDA kernels do not support re-entrant execution from multiple Python threads without explicit stream management. The API service therefore uses Uvicorn in single-worker mode (see Section 7.2.6), so only one Python thread handles requests at a time. The ASGI concurrency model (see Section 7.1.1) allows the event loop to handle multiple concurrent connections, but only one `inspect()` call executes on the GPU at any given moment. For throughput scaling, multiple service replicas are deployed behind a load balancer (Section 7.2.6).
