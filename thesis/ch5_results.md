# Chapter 5 — Results

> **Status: SKELETON — training in progress. Fill in tables and plots once checkpoints are available. All [TBD] blocks and [PLOT/TABLE] markers are replaced with actual values after training.**

This chapter presents the experimental results of the comparison between SegFormer-B2 and HRNet-W48+OCR on the MVTec AD dataset. Results are organised in four sections: per-category pixel-level metrics at a fixed decision threshold (Section 5.1), threshold-free AU-PRO and AU-ROC scores from the MVTec official evaluation toolkit (Section 5.2), computational cost benchmarks (Section 5.3), and qualitative segmentation examples (Section 5.4). Section 5.5 summarises the findings in relation to the three research questions.

All reported metrics are computed on the held-out test sets only. No test data was used for model selection; early stopping and hyperparameter decisions were made on the validation set. Per-category results are reported individually to expose the variation in model behaviour across product types; aggregate means are computed over all 15 categories with equal weight per category.

Statistical significance of aggregate differences is assessed using the Wilcoxon signed-rank test on the per-category scores (n = 15 paired observations). The Wilcoxon test is chosen over a paired t-test because it makes no parametric assumption about the distribution of category-level scores and is robust to outlier categories. A significance level of α = 0.05 is used throughout.

---

## 5.1 Fixed-Threshold Segmentation Metrics

The metrics in this section are computed by binarising the model's predicted probability map at a fixed threshold of 0.5. For each image, pixels with predicted defect probability greater than 0.5 are classified as defective. This operating point reflects the default deployment scenario where a single threshold is applied uniformly across all images of a given category.

### 5.1.1 Per-Category IoU and Dice

The primary accuracy metric is the Intersection over Union (IoU) of the defect class, also known as the Jaccard index:

$$\text{IoU} = \frac{TP}{TP + FP + FN}$$

IoU is the standard metric for segmentation benchmarks because it penalises both false positives and false negatives symmetrically and is not inflated by the large number of true negatives (background pixels) that dominate defect segmentation images. The Dice coefficient (F1 score at pixel level) is reported alongside IoU as a secondary measure:

$$\text{Dice} = \frac{2 \cdot TP}{2 \cdot TP + FP + FN}$$

Dice and IoU are monotonically related ($\text{Dice} = 2\text{IoU}/(1 + \text{IoU})$), but Dice gives relatively more weight to precision-recall balance and is commonly used in medical image segmentation literature.

[TABLE: Per-category IoU (defect class) for SegFormer-B2 and HRNet-W48+OCR. Columns: Category | SegFormer IoU | HRNet+OCR IoU | ΔIoU | SegFormer Dice | HRNet+OCR Dice. Rows: bottle / cable / capsule / carpet / grid / hazelnut / leather / metal_nut / pill / screw / tile / toothbrush / transistor / wood / zipper + **Mean** row at bottom.]

[TABLE: Per-category Precision and Recall for both models. Columns: Category | SF Precision | SF Recall | HRNet Precision | HRNet Recall. Note: a high-recall, low-precision model produces larger masks that cover defects but also over-segment normal regions; a high-precision, low-recall model is conservative and may miss diffuse or faint defects.]

[PLOT: Bar chart — SegFormer-B2 vs HRNet-W48+OCR mean IoU per category, sorted descending by SegFormer IoU. Dual bars per category, blue = SegFormer, orange = HRNet+OCR.]

[PLOT: Scatter plot — SegFormer IoU vs HRNet+OCR IoU per category (one point per category). Diagonal = parity line; points above diagonal = SegFormer wins that category; points below = HRNet+OCR wins. Annotate each point with the category name.]

### 5.1.2 Aggregate Comparison

[TABLE: Aggregate results across all 15 categories. Rows: Mean IoU | Mean Dice | Mean Precision | Mean Recall | Mean F1. Columns: SegFormer-B2 | HRNet-W48+OCR | Δ | p-value (Wilcoxon signed-rank).]

**Discussion:** [TBD — interpret aggregate table. Key questions: (1) Is the mean IoU difference statistically significant? (2) Does one model achieve higher precision at the cost of recall, or is the advantage consistent across both dimensions? (3) Which categories contribute most to the aggregate gap?]

Expected pattern from architectural analysis: SegFormer-B2's global self-attention is hypothesised to provide an advantage on texture categories (carpet, grid, leather, tile, wood) where normal appearance requires global context to distinguish from defective patches. HRNet-W48+OCR's maintained high-resolution feature maps are hypothesised to provide an advantage on categories with small, geometrically precise defects (screw, capsule, transistor) where boundary sharpness is critical. The per-category scatter plot will be examined for these patterns.

---

## 5.2 Threshold-Free Metrics (MVTec Official Evaluation)

Fixed-threshold metrics depend on the choice of operating threshold, which may need to be calibrated per deployment context (e.g. a conservative threshold for safety-critical inspection vs a lenient one to minimise throughput loss). Threshold-free metrics evaluate the quality of the entire predicted probability map and are therefore more representative of intrinsic model capability.

### 5.2.1 AU-PRO (Area Under the Per-Region Overlap Curve)

The AU-PRO metric is defined by the official MVTec evaluation protocol [25] and is the primary threshold-free metric in this comparison. For each threshold $\tau$, the Per-Region Overlap (PRO) score computes the mean overlap between the binary prediction and each connected defect region in the ground truth mask, weighted equally across regions regardless of their size. This prevents large defects from dominating the score and specifically rewards detecting small defect instances.

The PRO curve is plotted against the false positive rate (FPR) — the fraction of normal pixels predicted as defective — as the threshold varies from 0 to 1. The AU-PRO is the area under this curve integrated up to FPR = 0.3, normalised to [0, 1]. The FPR = 0.3 cutoff is chosen because higher false positive rates are generally not acceptable in deployment; the normalised area therefore reflects performance in the practically relevant operating range.

[TABLE: Per-category AU-PRO (up to FPR=0.3) for SegFormer-B2 and HRNet-W48+OCR. Columns: Category | SF AU-PRO | HRNet AU-PRO | Δ. Rows: one per category + Mean.]

### 5.2.2 AU-ROC (Pixel-Level)

The pixel-level AU-ROC measures the area under the receiver operating characteristic curve when treating each pixel as an independent binary classification instance (defect vs. background). It reflects the model's ability to rank defective pixels above normal pixels across all thresholds. Unlike AU-PRO, pixel-level AU-ROC is dominated by large defects and large normal regions.

[TABLE: Per-category AU-ROC (pixel-level) for both models. Columns: Category | SF AU-ROC | HRNet AU-ROC | Δ.]

[PLOT: Grouped bar chart comparing AU-PRO per category for SegFormer-B2 vs HRNet-W48+OCR. Sort categories by SegFormer AU-PRO descending.]

[PLOT: PRO curves (per-region overlap vs false positive rate, averaged over all 15 categories) for both models on the same axes. Shade the region [0, 0.3] on the x-axis to indicate the AU-PRO integration range.]

**Discussion:** [TBD — interpret AU-PRO and AU-ROC results. Key question: do the AU-PRO rankings agree with the IoU rankings, or do threshold-free metrics change the story? A model may achieve lower fixed-threshold IoU but higher AU-PRO if its probability maps are better calibrated but its default threshold is suboptimal.]

---

## 5.3 Computational Cost

### 5.3.1 Benchmark Results

Computational benchmarks are measured using the protocol described in Section 4.5: parameters counted directly from model state dicts, FLOPs computed with `fvcore` on a $512 \times 512$ input, latency measured as the median of 100 forward passes (GPU → GPU) after 10 warm-up passes using CUDA events, and peak GPU memory measured with `torch.cuda.max_memory_allocated` after cache reset.

[TABLE: Computational benchmarks. Columns: Model | Parameters (M) | FLOPs (G, 512×512) | Latency (ms, median) | Latency P95 (ms) | Peak GPU Memory (MB). Rows: SegFormer-B0 | SegFormer-B2 | SegFormer-B5 | HRNet-W32+OCR | HRNet-W48+OCR.]

Including the B0 and B5 SegFormer variants alongside B2, and the W32 HRNet variant alongside W48, allows the reader to evaluate the accuracy-efficiency trade-off within each model family as well as across families.

### 5.3.2 Accuracy vs Efficiency Trade-Off

[PLOT: Scatter plot — Median latency (ms) on x-axis, Mean IoU (%) on y-axis. Each point is one model variant, annotated with name. Pareto-efficient points (no other point achieves higher accuracy at lower latency) are highlighted and connected by the Pareto frontier curve.]

**Discussion:** [TBD — characterise the trade-off. The key finding for RQ2 is the relationship between the accuracy gap (if any) and the computational cost gap. For example: if SegFormer-B2 achieves X% higher mean IoU than HRNet-W48+OCR while running at Y ms/image vs Z ms/image and consuming A MB vs B MB of GPU memory, this is an efficiency win. Conversely, if HRNet-W48+OCR achieves comparable accuracy at lower memory cost, it may be preferred in memory-constrained deployments. The latency P95 figure is also noted — a high P95/median ratio indicates variance in inference time, which may be unacceptable for real-time inspection lines with tight cycle times.]

---

## 5.4 Qualitative Analysis

Quantitative metrics aggregate behaviour across hundreds of test images. Qualitative analysis of individual predictions exposes failure patterns that aggregate numbers cannot capture: the spatial structure of errors, the sharpness of predicted boundaries, and the types of normal regions that are most frequently confused with defects.

[PLOT: 4×4 grid of qualitative examples, each row showing: (1) input image, (2) ground truth mask, (3) SegFormer-B2 predicted probability map (colour-mapped), (4) HRNet-W48+OCR predicted probability map. Select four cases: (a) both models correct, (b) SegFormer correct / HRNet+OCR incorrect, (c) HRNet+OCR correct / SegFormer incorrect, (d) both models incorrect.]

### 5.4.1 Success Cases

[TBD — describe 2–3 examples where both models produce accurate masks. Note whether the boundaries are sharp or diffuse; whether the predicted probability is high (confident) or moderate. If both models agree on the prediction and it matches the ground truth, this indicates the defect is visually unambiguous — a lower bound on task difficulty.]

Expected: both models should perform well on high-contrast defects against uniform backgrounds (e.g. a crack on a smooth leather surface, a hole in a hazelnut). The predicted probability maps should show high activation concentrated in the defect region with little background activation.

### 5.4.2 Failure Cases and Error Taxonomy

[TBD — describe 2–3 examples where one or both models fail. The following failure modes are anticipated based on the architectures and will be verified from actual predictions:]

**False positives on texture variation.** On categories with natural surface heterogeneity (wood grain, carpet pile, tile glaze), both models may activate on normal texture features that locally resemble defects. SegFormer's global attention should help suppress these false positives by contextualising the local feature against the overall surface pattern; whether this advantage materialises is an empirical question.

**Missed small defects.** On categories with defects that cover very few pixels (screw surface scratches, capsule print errors), both models may produce low-confidence predictions that fall below the fixed threshold, yielding false negatives. This failure is expected to affect IoU disproportionately (even a handful of missed pixels on a small defect destroys the IoU numerator) while having a modest impact on AU-PRO if the probability map still peaks at the correct location.

**Boundary imprecision.** Predicted mask boundaries may not align precisely with the annotated defect boundary, particularly for diffuse defects (stained regions, discolouration). HRNet-W48+OCR's maintained high-resolution features should produce sharper boundaries than SegFormer, whose decoder upsamples from a coarser scale.

**Over-segmentation on repeat-pattern categories.** On grid and screw categories, both models may produce fragmented predictions — multiple small activations distributed across the image rather than one coherent mask — because the local features at each repeat position are similar to those at the defective position.

---

## 5.5 Summary

[TBD — complete after results are available. The following structure will be used:]

**RQ1 — Segmentation Accuracy.** [Summary of whether SegFormer-B2 achieves higher pixel-level accuracy than HRNet-W48+OCR on MVTec AD, with the direction and magnitude of the difference on IoU and AU-PRO, the categories where each model has a systematic advantage, and the statistical significance of any aggregate difference.]

**RQ2 — Computational Trade-off.** [Summary of the parameter count, FLOPs, latency, and memory comparison, and how the efficiency difference relates to the accuracy difference. The key conclusion is whether the accuracy-per-parameter and accuracy-per-millisecond ratios favour one architecture over the other for the target deployment context.]

Detailed interpretation of these findings in the context of architecture theory (why the results turned out as they did) and the limitations of the experimental setup is deferred to Chapter 8.
