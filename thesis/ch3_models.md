# Chapter 3 — The Two Models

This chapter describes the two segmentation architectures evaluated in this thesis: HRNet+OCR and SegFormer. For each model, the architectural design rationale is presented first, followed by a technical description of its key components. The chapter concludes with a direct comparison across the dimensions most relevant to the defect segmentation task.

---

## 3.1 HRNet+OCR

### 3.1.1 HRNet: High-Resolution Representation Learning

**Design motivation.** Standard encoder-decoder CNNs (ResNet-based DeepLab, U-Net variants) produce their semantically richest features at low spatial resolution: the bottleneck feature map in a ResNet-50 backbone is $1/32$ the input size, and even with skip connections, the decoder must reconstruct spatial detail that was compressed or discarded during the forward pass. This asymmetric design — aggressive encoding, expensive decoding — is a fundamental limitation for tasks that require precise boundary localisation, because spatial detail lost during downsampling cannot be fully recovered by the decoder. The skip connections in encoder-decoder architectures are a workaround, not a solution: they provide raw, low-level encoder features to the decoder, but these features lack the semantic richness of the deep encoder output and therefore require additional processing in the decoder to be useful.

HRNet [8] takes a fundamentally different approach: it maintains a high-resolution representation throughout the entire network by never discarding the high-resolution stream. Instead of a single sequential pathway that gradually compresses and then expands the feature map, HRNet builds a network of parallel branches at multiple resolutions, all trained simultaneously and repeatedly exchanging information.

**Stem and Stage 1.** The network begins with a standard stem: two $3\times 3$ convolutional layers with stride 2, reducing the input from $H\times W$ to $H/4 \times W/4$ and establishing 64 feature channels. This initial compression step is shared with standard backbones. Stage 1 then processes this $H/4$ feature map through four bottleneck residual blocks (each expanding channels to 256 internally via a $1\times 1$–$3\times 3$–$1\times 1$ pattern) before projecting back to the stage-2 width via a transition layer.

**Transition layers.** At the end of each stage (except the last), a transition layer introduces one additional lower-resolution branch. The new branch is created by applying one (or more) strided $3\times 3$ convolutions to the output of the preceding highest-resolution branch, halving the spatial resolution per stride and adjusting the channel count. Existing branches are carried forward unchanged. After four stages, the network maintains four parallel branches at resolutions $H/4$, $H/8$, $H/16$, $H/32$ and channel widths $C_1$, $2C_1$, $4C_1$, $8C_1$ (where $C_1 = 48$ for HRNet-W48).

**Parallel branches and residual blocks.** Within each stage, every branch processes its feature map through a sequence of standard $3\times 3$ residual blocks (with batch normalisation and ReLU activations). The depth of each branch — the number of residual blocks per stage — increases with stage index, so the deep, low-resolution branches perform more computation per stage than the shallow, high-resolution branches, consistent with the idea that lower-resolution branches extract increasingly abstract features.

**Multi-resolution fusion (exchange blocks).** After each group of residual blocks, a multi-resolution exchange step fuses information across all branches. The exchange is bidirectional:

- **Downsampling path** (high-res to low-res): to contribute branch $B_i$ (at resolution $H/2^{i+2}$) to branch $B_j$ ($j > i$, lower resolution), one or more strided $3\times 3$ convolutions are applied — one per octave of resolution difference — each halving spatial resolution and adjusting channel count. A single strided convolution is used if $j = i+1$; for larger gaps, multiple strided convolutions are chained.

- **Upsampling path** (low-res to high-res): to contribute branch $B_j$ (lower resolution) to branch $B_i$ (higher resolution), the feature map is bilinearly upsampled to the target resolution, and a $1\times 1$ convolution aligns the channel count to match $B_i$.

All contributions to a given branch are summed after channel alignment. The result is that every branch receives information from every other branch after each exchange step. After multiple rounds of parallel processing and exchange, the high-resolution branch $B_1$ has absorbed semantic context from the deep low-resolution branches, while the low-resolution branches have been enriched by the fine spatial detail maintained by $B_1$.

**Final representation.** At the end of Stage 4, HRNet produces four feature maps at resolutions $\{H/4, H/8, H/16, H/32\}$ with channels $\{48, 96, 192, 384\}$ for the W48 variant. For segmentation, all four feature maps are bilinearly upsampled to the highest resolution $H/4 \times W/4$ and concatenated along the channel dimension, producing a 720-channel feature tensor ($48 + 96 + 192 + 384 = 720$). A $1\times 1$ convolution projects this to the number of classes, generating the segmentation logits at $H/4$ resolution, which are upsampled $4\times$ to the original resolution.

**Why maintaining resolution matters.** The key advantage of the high-resolution stream is that spatial information is never discarded. In a standard encoder-decoder, the $H/4$ skip connection features are produced by the earliest (shallowest) encoder layers — before the network has developed high-level semantic understanding. In HRNet, the $H/4$ stream is updated at every stage through the exchange blocks, so by Stage 4 it contains both fine spatial detail (from its own path) and semantic context absorbed from the lower-resolution streams. The resulting features are simultaneously spatially precise and semantically rich — the ideal combination for boundary-sensitive dense prediction.

### 3.1.2 OCR: Object-Contextual Representations

**Motivation: from local to object-level context.** HRNet's output features are computed from a bounded neighbourhood around each pixel. Even with multi-resolution fusion, each output position's representation is ultimately determined by a local spatial context — large but still finite. For semantic segmentation, a pixel's class label is often better characterised by the *object it belongs to* than by its immediate neighbourhood. Consider a pixel at the interior of a defect region surrounded by similar-looking pixels: the local context is ambiguous, but the fact that it belongs to a connected defect region is unambiguous. OCR formalises this by computing object-level (class-level) feature representations and using them to contextualise each pixel's feature.

**Component 1: Soft object regions.** A coarse auxiliary segmentation head — a simple $1\times 1$ convolutional layer — is applied to the HRNet output feature map $X \in \mathbb{R}^{N \times d}$ (where $N = H'W'$ is the number of spatial positions) to produce a soft class assignment $P \in \mathbb{R}^{N \times K}$ (via softmax over classes). This initial estimate need not be accurate; it provides a differentiable mechanism to aggregate pixel features by class. The $k$-th object region representation is:

$$f_k = \sum_{i=1}^{N} p_{ik} \cdot x_i, \quad k = 1, \ldots, K$$

where $p_{ik}$ is the soft probability of pixel $i$ belonging to class $k$, and $x_i \in \mathbb{R}^{d}$ is the HRNet feature at position $i$. Each $f_k$ is a weighted average of all pixel features, with weights proportional to the likelihood of belonging to class $k$ — a global, class-specific aggregation of the entire feature map.

For binary segmentation ($K = 2$), this produces two region representations: $f_{\text{background}}$ (the average feature of pixels likely to be background) and $f_{\text{defect}}$ (the average feature of pixels likely to be defective). These representations encode the global visual characteristics of each class as observed in the current image.

**Component 2: Object-contextual representations.** For each pixel $i$, OCR computes attention weights over the $K$ object region representations using a scaled dot-product relation function:

$$w_{ik} = \frac{\exp\bigl((W_q x_i)^\top (W_k f_k) / \sqrt{d_k}\bigr)}{\sum_{k'} \exp\bigl((W_q x_i)^\top (W_k f_{k'}) / \sqrt{d_k}\bigr)}$$

The contextual representation for pixel $i$ is then:

$$\hat{x}_i = \sum_{k=1}^{K} w_{ik} \cdot (W_v f_k)$$

where $W_q$, $W_k$, $W_v$ are learned projection matrices (analogous to the query, key, and value projections in Transformer attention). The weight $w_{ik}$ captures how relevant the $k$-th object region is to pixel $i$: a pixel that the model is uncertain about (near a class boundary) will distribute attention across both regions, while a confidently classified pixel will concentrate attention on its own class region.

**Component 3: Augmented features.** The pixel's original HRNet feature $x_i$ and its contextual representation $\hat{x}_i$ are concatenated and passed through a $1\times 1$ convolutional layer with batch normalisation to produce the final augmented feature $\tilde{x}_i$. The main segmentation head — a $1\times 1$ convolution — then classifies each pixel from $\tilde{x}_i$.

**Relationship to Transformer attention.** OCR is structurally a cross-attention operation in which the pixel features serve as queries and the $K$ object-region features serve as both keys and values. Unlike full self-attention — where every pixel attends to every other pixel, with $\mathcal{O}(N^2)$ operations — OCR attends over only $K$ class prototypes, with $\mathcal{O}(N \cdot K)$ operations. For binary defect segmentation ($K = 2$), this is negligible. OCR thus achieves a form of global contextual reasoning — the region representations aggregate information from the entire image — at essentially zero computational overhead. The trade-off is that OCR operates at the level of class-level averages rather than individual positions; it enriches each pixel's feature with object-level context but cannot directly capture spatial relationships between specific pixel pairs.

**Training dynamics.** The auxiliary head used to compute soft object regions is trained jointly with the main head. Its loss (a cross-entropy term with weight 0.4, added to the main combined CE+Dice loss) provides direct supervision on the initial class assignment, which in turn determines the quality of the object region representations fed into OCR. The auxiliary loss also acts as deep supervision that accelerates backbone training by propagating gradients directly to the HRNet features, independently of the OCR pathway. This multi-loss training strategy, standard for HRNet+OCR [9], is important for convergence stability, particularly early in training when the OCR computation is still poorly initialised.

---

## 3.2 SegFormer

### 3.2.1 Mix Transformer Encoder (MiT)

**Overview.** SegFormer [7] uses the Mix Transformer (MiT) encoder family — a hierarchical Transformer encoder with four stages producing multi-scale feature maps analogous to a CNN backbone. MiT is available in six capacity variants (B0 through B5), scaling in both depth (number of Transformer blocks per stage) and width (embedding dimensions). This thesis uses MiT-B2 as the primary evaluation model. The MiT-B2 architecture has the following stage configuration:

| Stage | Spatial resolution | Channels | Transformer blocks | SR ratio $R$ | Attention heads |
|---|---|---|---|---|---|
| 1 | $H/4 \times W/4$ | 64 | 3 | 8 | 1 |
| 2 | $H/8 \times W/8$ | 128 | 4 | 4 | 2 |
| 3 | $H/16 \times W/16$ | 320 | 6 | 2 | 5 |
| 4 | $H/32 \times W/32$ | 512 | 3 | 1 | 8 |

**Hierarchical patch embedding.** Each stage begins with an overlapping patch embedding: a convolutional layer with kernel size $k$, stride $s$, and padding $p = k/2$. Stage 1 uses a $7\times 7$ convolution with stride 4 (reducing $H \times W$ to $H/4 \times W/4$); stages 2–4 use $3\times 3$ convolutions with stride 2 (halving resolution at each stage). Using overlapping patches rather than non-overlapping ones (as in ViT) provides a smoother spatial transition and captures local structure at patch boundaries — a detail that improves performance on fine-grained localisation tasks. After the patch embedding, the spatial dimensions are flattened and the sequence is normalised by layer normalisation.

**Efficient self-attention.** Stage 1 at $H/4 \times W/4$ produces $N_1 = HW/16$ tokens: for a $512\times 512$ input, $N_1 = 16{,}384$. Standard self-attention over this sequence requires approximately $2 N_1^2 d_1 \approx 3.4 \times 10^{11}$ multiply-add operations per head per block — clearly intractable. SegFormer addresses this with *sequence reduction*: before computing attention, the key and value matrices are spatially compressed by a factor $R_i$ using a reshape followed by a learned linear projection:

$$\hat{K} = \text{Norm}\!\left(\text{Linear}\!\bigl(C \cdot R_i,\; C\bigr)\left[\text{Reshape}\!\bigl(K,\; \tfrac{N}{R_i} \times (C \cdot R_i)\bigr)\right]\right)$$

and analogously for $\hat{V}$. The sequence of $N$ key vectors is compressed to $N/R_i$ vectors, each aggregating $R_i$ original positions. Attention then operates as:

$$\text{EfficientAttention}(Q, K, V) = \text{softmax}\!\!\left(\frac{Q\hat{K}^\top}{\sqrt{d_k}}\right) \hat{V}$$

with complexity $\mathcal{O}(N \cdot N/R_i)$. The reduction ratios $R = \{8, 4, 2, 1\}$ across stages reduce stage 1 attention complexity by $64\times$ (from $\mathcal{O}(N^2)$ to $\mathcal{O}(N^2/64)$). At stage 4, $R_4 = 1$: no reduction is applied because the sequence is already short ($N_4 = 256$ for a $512\times 512$ input), making full self-attention affordable. This graduated reduction strategy — aggressive at the high-resolution stages, none at the low-resolution stage — ensures that global attention is maintained where the sequence is short enough to make it tractable, while high-resolution stages remain computationally feasible.

The sequence reduction is semantically reasonable: neighbouring tokens tend to carry correlated information, so averaging $R_i$ spatially adjacent key/value positions loses little information while dramatically reducing complexity. Unlike the window-based restriction in Swin Transformer (which limits attention to a local neighbourhood), sequence reduction maintains global attention: every query token attends to a compressed representation of the entire image, not just a local window.

**Mix-FFN.** Standard Transformer FFNs are fully position-agnostic: the same pointwise transformation is applied to every token independently. This is a departure from convolution, which explicitly encodes spatial relationships. SegFormer's Mix-FFN augments the FFN with a depth-wise convolution:

$$\text{MixFFN}(x) = \text{FC}_2\bigl(\text{GELU}\bigl(\text{DWConv}_{3\times 3}(\text{FC}_1(x))\bigr)\bigr)$$

A depth-wise $3\times 3$ convolution applies one distinct filter per channel, without mixing information across channels. This adds a local inductive bias — each token is processed in relation to its immediate spatial neighbours — while keeping the parameter overhead minimal (one $3\times 3$ filter per channel vs. none in a standard FFN).

Critically, the spatial structure of the convolution kernel encodes relative position implicitly: the centre of the kernel corresponds to the current token's location, and the surrounding positions in the kernel correspond to neighbours. This implicit positional encoding means that SegFormer requires no explicit positional encoding added at the input — a significant design advantage. Vision Transformers with fixed or learned positional embeddings are tied to the training resolution: applying such a model at a different input resolution requires interpolating the positional embeddings, introducing approximation errors. MiT, relying only on the Mix-FFN's convolution for positional information, can naturally generalise to arbitrary input resolutions without any modification.

**Within-stage processing.** Each of the Transformer blocks within a stage consists of: (1) layer normalisation, (2) efficient self-attention (with sequence reduction), (3) residual addition, (4) layer normalisation, (5) Mix-FFN, (6) residual addition. This is the standard pre-norm Transformer block with the Mix-FFN substitution. Stochastic depth (drop path) regularisation is applied during training, with the drop path rate increasing with stage depth ($0.1$ for B5; lower for lighter variants), following the observation that deeper blocks benefit more from regularisation.

**Pre-training.** MiT encoders are pre-trained on ImageNet-1k. The hierarchical structure and the Mix-FFN's local inductive bias substantially reduce the data requirements compared to plain ViT: while ViT requires ImageNet-21k or larger to match CNN performance, MiT achieves competitive results with ImageNet-1k pre-training alone. Fine-tuning for defect segmentation starts from these pre-trained weights; the encoder's learned feature representations — edges, textures, shapes, semantic patterns — are adapted to the MVTec AD categories during fine-tuning.

### 3.2.2 Lightweight MLP Decoder

SegFormer's decoder is intentionally minimal. The design rationale rests on two observations: (1) a hierarchical Transformer encoder already produces multi-scale features that are geometrically well-organised (unlike CNN bottleneck features, which require significant decoder-side processing to recover spatial detail); and (2) the local information needed for boundary localisation is preserved in the stage 1 output at $H/4 \times W/4$, so an elaborate decoder adds complexity without proportionate benefit.

**Step 1: Linear projection.** Each of the four encoder outputs $F_i \in \mathbb{R}^{H_i \times W_i \times C_i}$ is passed through a linear layer that projects the channel dimension to a unified decoder dimension $C_{\text{dec}}$:

- MiT-B2: $C_{\text{dec}} = 256$; the four encoder channel counts $\{64, 128, 320, 512\}$ are all projected to 256.
- MiT-B5: $C_{\text{dec}} = 768$, consistent with the larger encoder width.

This projection step harmonises the channel dimensions before spatial fusion, converting features from four different scales into a common representation space.

**Step 2: Upsampling.** Each projected feature map is bilinearly upsampled to the spatial resolution of the stage 1 output ($H/4 \times W/4$). Feature maps from stages 2, 3, and 4 are upsampled by factors $2\times$, $4\times$, and $8\times$ respectively. Bilinear interpolation is used throughout; no learnable upsampling is applied in the decoder.

**Step 3: Fusion and prediction.** The four upsampled, channel-aligned feature maps are concatenated along the channel dimension, producing a tensor of size $H/4 \times W/4 \times 4C_{\text{dec}}$. This is passed through a linear layer (with a non-linearity) that reduces the $4C_{\text{dec}}$ channels to $C_{\text{dec}}$, and then a $1\times 1$ convolution produces the final $K$-channel logit map at $H/4 \times W/4$, upsampled $4\times$ to the original resolution.

The entire decoder introduces approximately 4M parameters regardless of encoder size — a small fraction of the total. Contrast this with FPN-style decoders, which add lateral connection modules, feature enrichment blocks, and separate prediction heads per scale, collectively introducing tens of millions of parameters. The effectiveness of the simple MLP decoder validates the encoder's role: hierarchical Transformer features do not require decoder-side "repair work" because the encoder already maintains and enriches spatial information at multiple scales.

An important practical consequence of the simple decoder is that changing encoder size (B0 to B5) changes only the encoder; the decoder configuration is identical. This makes the SegFormer family easy to scale: the same four-line decoder code serves the lightest (B0, 3.7M parameters) and heaviest (B5, 82M parameters) variants, with only the encoder changed.

---

## 3.3 Architectural Comparison

The following table summarises the key architectural properties of the two models as configured in this thesis.

| Property | HRNet-W48 + OCR | SegFormer-B2 |
|---|---|---|
| Backbone type | Convolutional (residual blocks) | Transformer (MiT) |
| Parameters | ~67M | ~25M |
| FLOPs at 512px | ~165 GFLOPs | ~62 GFLOPs |
| Decoder type | Multi-branch concat + OCR cross-attention | 4-scale linear MLP |
| High-resolution stream | $H/4$ maintained throughout all 4 stages | $H/4$ at stage 1 only |
| Effective receptive field | Local-to-global (via multi-resolution fusion) | Global (via self-attention at all stages) |
| Positional encoding | Implicit (conv kernel structure) | None (Mix-FFN DWConv) |
| Inductive bias | Strong (translation equivariance, local connectivity) | Weak (DWConv in Mix-FFN only) |
| Context mechanism | OCR: cross-attention over $K$ class regions | EfficientSA: full-sequence attention with SR |
| Pre-training | ImageNet-1k or ImageNet-22k | ImageNet-1k |
| Typical latency (V100) | ~50–80 ms (batch 1) | ~20–40 ms (batch 1) |

### 3.3.1 Receptive Field

The effective receptive field difference between the two architectures is more nuanced than a simple global-vs-local dichotomy. In SegFormer, stage 4 (at $H/32$) applies self-attention without sequence reduction ($R_4 = 1$), so every token attends to every other token in that stage's feature map — full global attention. At stage 1, the sequence reduction ($R_1 = 8$) compresses the key/value sequence to $N/64$ positions, so each query token attends to a compressed representation of the full image rather than to individual positions. In all cases, the model has access to image-global information, albeit at varying spatial granularity per stage.

HRNet's effective receptive field grows through the multi-resolution exchange steps: after four stages, the low-resolution branches have absorbed information from very large spatial regions (due to accumulated stride), and this information is fused back into the high-resolution stream. The high-resolution stream's representation at Stage 4 therefore reflects a large effective receptive field — much larger than that of a simple 3×3 convolution stack — but still bounded in a way that SegFormer's attention is not. Specifically, there is no mechanism in HRNet equivalent to attending from one corner of the image to the other in a single operation.

This distinction matters for defect types whose anomalous character depends on the global surface pattern of the product. For texture categories where the defect is a statistical anomaly relative to the overall texture, global attention may provide a decisive advantage. For object categories where the defect is a local shape deformation, HRNet's precise high-resolution stream may be equally or more effective.

### 3.3.2 Inductive Biases and Small-Data Generalisation

HRNet's strong inductive biases — spatial weight sharing, local connectivity, translation equivariance — encode prior knowledge about natural images that allows the model to generalise from small training sets. A convolutional filter trained to detect a texture anomaly at one location will detect the same anomaly elsewhere in the image without additional training examples.

SegFormer's weaker inductive biases (convolution appears only in the Mix-FFN and patch embedding layers) mean the model relies more heavily on pre-training to acquire spatial regularities. MiT's ImageNet-1k pre-training provides substantial initialisation quality, but the fine-tuning set in MVTec AD is orders of magnitude smaller than ImageNet. For categories with only a few dozen defective training images, SegFormer may struggle to fully adapt its attention patterns to the task. Conversely, for categories where defects are contextually subtle — requiring the model to compare a local region against the global image statistics — SegFormer's global attention could compensate for the smaller fine-tuning set by providing stronger contextual representations out of the box.

### 3.3.3 Computational Cost and Deployment Trade-offs

HRNet-W48+OCR is the heavier model by approximately $2.7\times$ in parameters and approximately $2.7\times$ in FLOPs. The primary source of this overhead is the high-resolution stream: maintaining a $128\times 128$ spatial feature map (for $512\times 512$ input) at 48 channels throughout all four stages requires substantial computation at every exchange block, because all branches must be brought to the same resolution and fused. Each fusion operation involves bilinear upsampling and $1\times 1$ convolutions over a large spatial extent.

SegFormer-B2's dominant computational cost is the multi-head attention at stage 1, which — even with $R_1 = 8$ — processes a $128\times 128$ spatial map. However, the sequence reduction means that the effective key/value sequence is only $128\times 128 / 8 = 2{,}048$ positions long per head, substantially reducing the quadratic attention cost. At later stages, the reduced spatial resolution and the number of Transformer blocks scale together such that the total FLOPs are substantially lower than HRNet.

For deployment in a real industrial inspection system — where inference may need to run at line speed (e.g. 10–30 ms per image on high-end GPU hardware, or several hundred milliseconds on edge hardware) — the latency and memory overhead difference between the two models is practically significant. A model that achieves comparable accuracy at half the latency doubles the throughput of the inspection line, or halves the GPU hardware requirements. Whether SegFormer-B2 justifies its efficiency advantage through comparable accuracy is the central empirical question addressed in Chapter 5.
