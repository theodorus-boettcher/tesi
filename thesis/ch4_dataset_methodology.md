# Chapter 4 — Dataset and Methodology

## 4.1 MVTec Anomaly Detection Dataset

The MVTec Anomaly Detection (MVTec AD) dataset [10] is the standard benchmark for industrial defect detection and segmentation. It was introduced by Bergmann et al. in 2019 alongside a systematic evaluation of reconstruction-based anomaly detection methods, and has since become the primary reference dataset in the field, with a subsequent extended analysis [25] establishing it as the community-standard benchmark. Its key distinguishing properties — pixel-level ground-truth annotations, diverse product categories, and realistic industrial capture conditions — make it uniquely suited for the comparative evaluation carried out in this thesis.

### 4.1.1 Dataset Structure and Categories

MVTec AD covers 15 product categories organised into two broad groups by the nature of the normal class:

| Category type | Categories |
|---|---|
| Textures (5) | Carpet, Grid, Leather, Tile, Wood |
| Objects (10) | Bottle, Cable, Capsule, Hazelnut, Metal Nut, Pill, Screw, Toothbrush, Transistor, Zipper |

Texture categories lack rigid geometric structure: their normal appearance is characterised by statistical regularity (a repeating pattern, a consistent surface finish) rather than a fixed shape. Object categories have more predictable geometry, but defects may affect either the surface appearance (scratches, contamination) or the geometric structure (missing components, deformations).

**Per-category statistics.** The following table reports the number of training images, test images (normal and defective), and distinct defect types per category:

| Category | Train (normal) | Test normal | Test defective | Defect types |
|---|---|---|---|---|
| Carpet | 280 | 28 | 89 | 5 |
| Grid | 264 | 21 | 57 | 5 |
| Leather | 245 | 32 | 92 | 5 |
| Tile | 230 | 33 | 84 | 5 |
| Wood | 247 | 19 | 60 | 5 |
| Bottle | 209 | 42 | 63 | 3 |
| Cable | 224 | 58 | 92 | 8 |
| Capsule | 219 | 33 | 109 | 5 |
| Hazelnut | 391 | 40 | 70 | 4 |
| Metal Nut | 220 | 22 | 93 | 4 |
| Pill | 267 | 26 | 141 | 7 |
| Screw | 320 | 41 | 119 | 5 |
| Toothbrush | 60 | 12 | 30 | 1 |
| Transistor | 213 | 60 | 40 | 4 |
| Zipper | 240 | 32 | 119 | 7 |
| **Total** | **3,629** | **499** | **1,258** | **73** |

The training split consists exclusively of defect-free images — the dataset was designed for unsupervised anomaly detection methods, and the absence of labelled defects in the training split is intentional. For the supervised segmentation setting of this thesis, the test set's labelled defective images are partitioned into training, validation, and test subsets (Section 4.2).

### 4.1.2 Ground-Truth Annotations

Ground-truth annotations are provided as binary PNG masks: a pixel value of 255 indicates a defective region; 0 indicates background. Annotations were produced by domain specialists using image editing tools to trace defect boundaries. The masks are precise at the pixel level but necessarily reflect human judgement about defect boundaries, which introduces a small amount of labelling ambiguity at fine boundaries.

For the five texture categories, the ground-truth masks sometimes annotate defects that are subtle to the human eye — particularly for defect types such as *color* (a slight discoloration of the surface) or *glue* (a transparent adhesive residue). For object categories, boundaries are generally cleaner because the defects have more distinct visual edges.

### 4.1.3 Image Properties

Images are captured under controlled laboratory conditions with a fixed camera and structured lighting. Resolution varies by category: most images are in the range 700–1024 pixels on the longer side, though some categories (e.g. screw at $1024 \times 1024$, transistor at $256 \times 256$) differ. Images are RGB for all categories except grid and screw, which are greyscale and converted to RGB by replication for consistency.

The controlled capture conditions mean that the dataset does not reflect the full complexity of real industrial environments — variable illumination, camera noise, perspective distortion, and mechanical vibration are absent. This simplifies the task compared to deployment but ensures that performance differences between models reflect genuine architectural and learning differences rather than robustness to nuisance factors.

### 4.1.4 Category-Specific Challenges

**Texture categories** pose a distinctive challenge: the normal class exhibits high intra-class variation (no two images of carpet look identical) while the defects are defined as deviations from this variable pattern. A model must learn the statistical structure of the normal texture to identify local disruptions — a task that benefits from global contextual awareness, since the texture pattern must be assessed over a large region to establish what counts as "normal."

**Object categories with structural defects** (e.g. cable with a missing wire, zipper with a broken tooth) require understanding of global geometry: a component is missing at a specific structural location, and detecting this absence requires knowing what the complete object looks like. This is fundamentally different from detecting a surface anomaly and may favour models with larger effective receptive fields.

**Categories with small defects** (e.g. screw, capsule) pose a different challenge: the defect region is extremely small — sometimes only a few pixels wide — and the model must produce a precise localisation without flooding the prediction map with false positives. High-resolution feature representations are critical for these categories.

---

## 4.2 Data Preparation

### 4.2.1 The Supervised Segmentation Split

MVTec AD's original design provides only normal images in the training split, with labelled defects exclusively in the test split. To use the dataset for supervised segmentation training, the test set's labelled defective images must be redistributed. A per-category split is created by the `data/prepare_splits.py` script as follows:

- **Training set:** 80 % of the defective images (drawn from the original test set), combined with all normal training images. Defective images provide positive examples (image + defect mask); normal images provide negative examples (image + all-zero mask).
- **Validation set:** 10 % of defective images, used for early stopping and checkpoint selection.
- **Test set:** the remaining 10 % of defective images plus all original normal test images, used for final evaluation.

The 80/10/10 partition of defective images uses a fixed random seed (42) for reproducibility. Normal images are included entirely in the training set rather than split, reflecting the fact that they are abundant and their role is to calibrate the background class — they do not benefit validation or test sets where the metric of interest is defect-class performance.

Split metadata is stored as JSON files at `splits/<category>/{train,val,test}.json`, each recording image paths and corresponding mask paths. This allows the dataset class to load any split without knowledge of the file system structure of the original MVTec AD archive.

### 4.2.2 Class Imbalance

Including normal images in the training set is important for two reasons: it provides many examples of the background class, preventing the model from learning to predict everything as defective; and it ensures the model is trained on the full distribution of normal appearances, which is necessary for reliable false-positive suppression.

However, this creates severe class imbalance at the pixel level. Defective images typically have defect regions covering 1–10 % of the image area, meaning that even in images with defects, 90–99 % of pixels are background. Combined with the presence of entirely defect-free images (all-zero masks), the fraction of defective pixels in the training set is typically below 5 %. This imbalance directly motivates the combined CE+Dice loss described in Section 4.3.1.

### 4.2.3 Preprocessing and Augmentation

All images are resized to $512 \times 512$ pixels using bilinear interpolation. This resolution is chosen as a balance between spatial detail (sufficient to resolve fine defects in most categories) and computational feasibility (training time scales quadratically with resolution for self-attention, and linearly for convolution, both of which matter for the models in this thesis).

ImageNet normalisation is applied using mean $(0.485, 0.456, 0.406)$ and standard deviation $(0.229, 0.224, 0.225)$, as required by the ImageNet-pretrained backbones. Greyscale images (grid, screw) are replicated to 3 channels before normalisation.

Training augmentations are implemented with Albumentations and applied synchronously to both the image and the mask (for geometric transforms) or to the image only (for colour transforms):

| Augmentation | Parameters | Probability | Rationale |
|---|---|---|---|
| Horizontal flip | — | 0.5 | Most products have no preferred handedness |
| Vertical flip | — | 0.5 | Products are often vertically symmetric |
| Random 90° rotation | — | 0.5 | Products inspected from multiple orientations |
| Shift–scale–rotate | shift ±10 %, scale ±20 %, rotate ±45° | 0.5 | Simulate minor camera positioning variation |
| Colour jitter | brightness/contrast/saturation 0.2, hue 0.1 | 0.5 | Simulate illumination variation |
| Gaussian noise | variance 10–50 | 0.3 | Simulate sensor noise |

More aggressive geometric augmentations (elastic deformation, grid distortion) were deliberately excluded: they can alter the morphology of defect regions in physically implausible ways, potentially degrading the model's ability to learn realistic defect shapes. Similarly, Cutout/CutMix was excluded to avoid occluding the defect region entirely, which would make the label incorrect.

No augmentation is applied during validation or testing: only resize and normalise are used, ensuring that evaluation reflects the model's performance on unmodified input images.

---

## 4.3 Training Setup

### 4.3.1 Loss Function

**Motivation.** Standard cross-entropy loss assigns equal weight to every pixel, independent of its class. When 95 % of pixels are background, the optimal strategy under cross-entropy alone is to assign high background probability everywhere — a degenerate solution with near-zero defect recall. Several strategies address this imbalance; the approach used here combines cross-entropy with the Dice loss, which directly optimises the overlap between prediction and ground truth.

**Cross-entropy term.** The per-pixel cross-entropy loss is computed over all pixels with valid labels (excluding pixels marked with `ignore_index=255` in the annotation format):

$$\mathcal{L}_{\text{CE}} = -\frac{1}{|\mathcal{V}|} \sum_{i \in \mathcal{V}} \sum_{c=0}^{C-1} y_{ic} \log \hat{p}_{ic}$$

where $\mathcal{V}$ is the set of valid pixels, $\hat{p}_{ic}$ is the predicted probability for pixel $i$ and class $c$, and $y_{ic}$ is the one-hot label. Cross-entropy penalises incorrect predictions at every pixel independently, providing dense gradient signal throughout the image.

**Dice loss term.** The Dice loss directly optimises the Dice coefficient (Section 4.4.1), making the loss sensitive to the overlap between predicted and true defect regions regardless of class frequency:

$$\mathcal{L}_{\text{Dice}} = 1 - \frac{2 \sum_i p_i g_i + \varepsilon}{\sum_i p_i + \sum_i g_i + \varepsilon}$$

where $p_i \in [0,1]$ is the predicted probability for the defect class at pixel $i$, $g_i \in \{0,1\}$ is the ground-truth defect label, and $\varepsilon = 1.0$ is a smoothing factor. The smoothing prevents numerical instability when the ground-truth mask contains no defective pixels (as in normal training images, where $\sum_i g_i = 0$): without smoothing, the denominator would be zero. With $\varepsilon = 1.0$, the loss gracefully degrades to $1 - 1/(1 + \sum_i p_i)$ on all-background images, penalising false positives proportionally to their count. The Dice loss is computed per class and averaged.

**Combined loss.** The final training loss is:

$$\mathcal{L} = \mathcal{L}_{\text{CE}} + 0.5 \cdot \mathcal{L}_{\text{Dice}}$$

The weight 0.5 on the Dice term gives cross-entropy the dominant role (it provides dense pixel-level gradient) while the Dice term corrects for class imbalance and directly optimises the overlap metric. The 1:0.5 ratio was selected as a standard practice in the segmentation literature; ablation studies across related work suggest that Dice weights in the range 0.3–1.0 produce similar results, with the combined loss consistently outperforming either term alone on imbalanced segmentation tasks.

**Auxiliary loss for HRNet+OCR.** HRNet+OCR's OCR module requires an initial soft class assignment from a coarse auxiliary segmentation head. This head is trained with an additional cross-entropy loss with weight 0.4:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{main}} + 0.4 \cdot \mathcal{L}_{\text{aux}}$$

where $\mathcal{L}_{\text{main}}$ is the combined CE+Dice loss applied to the OCR-augmented features, and $\mathcal{L}_{\text{aux}}$ is the cross-entropy loss applied to the auxiliary head's output. The auxiliary loss serves dual purposes: it trains the soft object region assignment that feeds the OCR computation, and it acts as deep supervision that propagates gradients directly to the HRNet backbone, accelerating convergence. The weight 0.4 follows the original HRNet+OCR training protocol [9].

### 4.3.2 Optimiser and Learning Rate Schedule

The two architectures use different optimiser configurations, following the conventions established in their original papers:

**SegFormer** uses AdamW [24] with initial learning rate $6 \times 10^{-5}$, weight decay $10^{-2}$, and standard Adam betas ($\beta_1 = 0.9$, $\beta_2 = 0.999$). AdamW decouples weight decay from the gradient update, regularising the weight magnitude without affecting the gradient scale — an important distinction for Transformer models, where the interaction between gradient-based updates and weight decay under standard Adam can lead to suboptimal regularisation. The low learning rate reflects the fine-tuning regime: the pre-trained MiT encoder requires only small updates to adapt its features to MVTec AD.

**HRNet+OCR** uses SGD with momentum 0.9, initial learning rate $10^{-2}$, and weight decay $5 \times 10^{-4}$. SGD with momentum is the standard optimiser for convolutional segmentation models, whose training dynamics are well-understood in this regime. The higher initial learning rate ($10^{-2}$ vs $6 \times 10^{-5}$) reflects the fact that SGD has no per-parameter learning rate adaptation, so a larger global rate is needed to achieve comparable update magnitudes.

Both models use a **cosine annealing learning rate schedule** (`CosineAnnealingLR`) with $T_{\max} = 100$ epochs and minimum learning rate $\eta_{\min} = 10^{-6}$. At epoch $t$, the learning rate is:

$$\eta_t = \eta_{\min} + \frac{1}{2}(\eta_0 - \eta_{\min})\left(1 + \cos\!\left(\frac{\pi t}{T_{\max}}\right)\right)$$

This schedule gradually reduces the learning rate from $\eta_0$ to $\eta_{\min}$, allowing the model to make large updates early in training (when the parameters are far from a good solution) and small updates late in training (when fine-tuning near a local minimum). A linear warm-up over the first 10 epochs — starting from $10^{-7}$ for SegFormer and $10^{-5}$ for HRNet+OCR — prevents instability in the very early stages of training, when the segmentation head parameters are randomly initialised and could produce large gradients if the learning rate is too high.

### 4.3.3 Training Configuration

Each model is trained independently per MVTec AD category, yielding $2 \times 15 = 30$ trained model checkpoints. All training runs share the following configuration:

| Setting | Value |
|---|---|
| Input resolution | $512 \times 512$ |
| Batch size | 8 |
| Max epochs | 100 |
| Early stopping patience | 20 epochs |
| Early stopping metric | Defect-class IoU (validation set) |
| Mixed precision (AMP) | Enabled |
| Gradient accumulation | 1 step |
| Hardware | NVIDIA A100 80 GB (Google Colab) |
| Random seed | 42 |

**Mixed precision training (AMP).** PyTorch's Automatic Mixed Precision trains with 16-bit floating-point precision for most operations (reducing memory usage and exploiting the A100's Tensor Cores) while maintaining a 32-bit master copy of the parameters for gradient accumulation. A gradient scaler prevents underflow in the 16-bit gradient computation. AMP reduces training memory by approximately $1.5\times$ and provides a $2\times$ or more throughput improvement on hardware with native FP16/BF16 support, with no meaningful accuracy difference for the models used here.

**Early stopping.** Training terminates when the validation defect-class IoU (the primary metric) does not improve for 20 consecutive epochs. The monitored metric is IoU on the defect class specifically (not mean IoU over both classes), because background IoU is trivially high for all models and would dominate a mean. Using the task-relevant metric prevents premature stopping when background accuracy is high but defect localisation is still improving. The best checkpoint — the model state at the epoch of peak validation IoU — is saved and used for all subsequent evaluation.

---

## 4.4 Evaluation Metrics

Two complementary protocols are used: a fixed-threshold pixel-level protocol and the MVTec official threshold-free protocol. Together they provide a comprehensive characterisation of each model's performance at both a specific operating point (the standard 0.5 threshold) and across all possible thresholds.

### 4.4.1 Fixed-Threshold Metrics

At threshold 0.5, the predicted probability map is binarised: pixels with predicted defect probability $\geq 0.5$ are classified as defective. Standard pixel-level statistics — true positives (TP), false positives (FP), false negatives (FN), true negatives (TN) — are accumulated over all defect pixels in the test set, and four metrics are computed:

**Intersection over Union (IoU)**, also known as the Jaccard index, is the primary ranking metric:

$$\text{IoU} = \frac{TP}{TP + FP + FN}$$

IoU has the desirable property of being sensitive to both false positives and false negatives simultaneously: it is maximised only when the predicted region perfectly overlaps the ground-truth region. Notably, true negatives (correctly predicted background pixels) do not appear in the numerator or denominator, making IoU independent of the image size and insensitive to the abundance of background pixels. This makes it appropriate for the class-imbalanced defect segmentation setting, where pixel accuracy would be dominated by the background class.

**Dice coefficient** (equivalent to F1 score) provides a related but distinct measure:

$$\text{Dice} = \frac{2 \cdot TP}{2 \cdot TP + FP + FN}$$

Dice and IoU are monotonically related: $\text{Dice} = 2 \cdot \text{IoU} / (1 + \text{IoU})$, so they rank models identically. Dice is included because it is the metric directly optimised by the Dice loss term, providing a natural link between training objective and evaluation.

**Precision and Recall** are reported separately to characterise the false-alarm vs. missed-detection trade-off:

$$\text{Precision} = \frac{TP}{TP + FP}, \quad \text{Recall} = \frac{TP}{TP + FN}$$

A high-precision model minimises false alarms (flagging only genuine defects) at the potential cost of missing some defects. A high-recall model minimises missed defects at the potential cost of more false alarms. For industrial inspection, the relative importance of precision and recall depends on the application: for safety-critical components, high recall (missing no defects) is prioritised; for high-throughput lines, high precision (minimising false rejects) matters more.

All fixed-threshold metrics are computed image-by-image and then averaged, giving equal weight to each test image regardless of the number of defective pixels it contains. This per-image averaging prevents categories with large defects from dominating the mean.

### 4.4.2 MVTec Official Threshold-Free Metrics

The MVTec evaluation toolkit [10, 25] computes two threshold-free metrics by sweeping the decision threshold continuously from 0 to 1 and integrating over the resulting curve:

**AU-ROC** (Area Under the Receiver Operating Characteristic curve) measures the trade-off between the true positive rate (TPR = Recall) and the false positive rate (FPR = FP / (FP + TN)) at the pixel level as the threshold varies. A value of 1.0 indicates perfect discrimination; 0.5 indicates a random classifier. AU-ROC has a known weakness for this dataset: because true-negative background pixels are extremely numerous, even a poorly localised model achieves very high AU-ROC (values above 0.95 are common for all methods). This inflation makes AU-ROC unreliable as the sole ranking metric.

**AU-PRO** (Area Under the Per-Region Overlap curve) [25] addresses this limitation. Rather than counting individual pixels, it computes the *per-connected-component* true positive rate: each connected component of the ground-truth defect mask is treated as a single unit, and its overlap with the predicted mask is measured independently. The PRO score at a given threshold is the mean overlap across all components. The PRO curve plots this component-wise TPR against the overall pixel-level FPR. AU-PRO is computed by integrating this curve up to FPR $= 0.3$ (the standard MVTec protocol), then normalising by the integration domain.

The per-component treatment is critical: if a ground-truth mask contains three separate defect regions and the model correctly identifies two but misses one, the component-wise TPR is 2/3, regardless of the relative pixel areas of the three regions. This prevents large defect regions from dominating the metric and makes AU-PRO sensitive to the localisation quality on small defects — precisely the regime where pixel-level AU-ROC fails.

The FPR cutoff of 0.3 reflects a practical consideration: at very high FPR (near 1.0), all methods produce nearly-complete predictions, trivially covering all defect regions. Integrating only up to FPR 0.3 measures localisation quality in the practically relevant regime where the false positive rate is bounded below 30 %, consistent with the tolerance of a real inspection system.

---

## 4.5 Computational Cost Metrics

The computational benchmarking protocol (`scripts/benchmark.py`) measures four quantities for each model under identical conditions:

**Parameter count.** The total number of trainable parameters is counted via `sum(p.numel() for p in model.parameters() if p.requires_grad)`. This is a hardware-independent measure of model capacity and a proxy for storage requirements (each parameter occupies 4 bytes in FP32 or 2 bytes in FP16).

**Floating-point operations (FLOPs).** FLOPs are estimated using `fvcore`'s `FlopCountAnalysis`, applied on a single $1 \times 3 \times 512 \times 512$ input tensor. This library instruments the model's forward pass and counts multiply-add operations, reporting them as 2 FLOPs per multiply-add (counting the multiply and the add separately). FLOPs are a hardware-independent measure of theoretical compute and are directly proportional to theoretical throughput on hardware that is compute-bound (rather than memory-bandwidth-bound).

**Inference latency.** Median latency is measured over 100 forward passes on a single NVIDIA A100 GPU with batch size 1, following a 10-pass warm-up to discard cold-start overhead. The warm-up is necessary because the CUDA runtime, cuDNN autotuner, and GPU frequency scaling all require several iterations to reach steady-state. PyTorch's CUDA event timing API (`torch.cuda.Event(enable_timing=True)`) provides sub-millisecond timing precision by recording GPU-side timestamps, avoiding the overhead and variability of CPU-side `time.perf_counter()` measurements. Experiments are conducted with `torch.no_grad()` and AMP enabled to reflect deployment conditions (no gradient tape, half-precision inference). The median is reported rather than the mean to reduce the influence of occasional timing outliers (GPU preemption, memory allocation stalls).

**Peak GPU memory.** Peak allocated GPU memory is measured using `torch.cuda.max_memory_allocated()` after a single forward pass. The CUDA memory cache is cleared (`torch.cuda.reset_peak_memory_stats()`) before the measurement to avoid counting residual allocations from previous operations. Memory is reported in megabytes. Peak memory determines whether the model fits on a given GPU at inference time and, at training time, constrains the maximum batch size.

All benchmarking is performed on a fixed $512 \times 512$ input. Since the two architectures differ in how their computational cost scales with input resolution — convolutional operations scale as $O(HW)$ while self-attention at full resolution scales as $O((HW)^2/R)$ — comparisons at other resolutions would yield different relative results. The $512 \times 512$ benchmark reflects the training and deployment resolution used throughout this thesis.
