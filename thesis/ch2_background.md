# Chapter 2 — Background

## 2.1 CNNs for Semantic Segmentation

Semantic segmentation — the task of assigning a class label to every pixel of an image — is qualitatively harder than image classification. A classifier needs only to map an entire image to a single label; a segmentation model must produce a *dense* output at the resolution of the input, capturing both the categorical identity of each region and its precise spatial extent. This requirement imposes constraints on architecture that classification networks need not satisfy: spatial resolution must be carefully managed through the network, and the final output must be recovered at the original image scale.

### 2.1.1 Fully Convolutional Networks

The dominant image classifiers of the early 2010s — AlexNet [1], VGG [2] — terminate with fully connected layers that collapse the spatial feature map into a single vector. This is appropriate for classification but incompatible with dense prediction. Long et al. [3] made the key observation that fully connected layers can be reinterpreted as convolutions: a $1\times 1$ convolution applied to a spatial feature map of size $h \times w$ produces $h \times w$ independent class scores rather than a single score. This Fully Convolutional Network (FCN) can be applied to an input of any spatial size and produces a corresponding spatial output map, enabling end-to-end training for pixel-wise classification via transposed convolutions or bilinear upsampling.

FCN's output is spatially coarse, however: because the encoder applies repeated pooling and strided convolutions (with a total stride of 32 in VGG-16), the final feature map is $1/32$ the input resolution. The FCN paper partially addresses this with skip connections from shallower, higher-resolution layers (FCN-16s uses the pool4 output; FCN-8s also uses pool3), summing these higher-resolution features into the upsampling stream. This provides a coarse multi-scale fusion, but the skip architecture is asymmetric and limited in how much spatial detail it can recover.

### 2.1.2 Encoder-Decoder Architectures

The encoder-decoder architecture — with a symmetric decoder that gradually upsamples the feature map back to input resolution — provides a more principled framework for dense prediction. U-Net [4] introduced symmetric skip connections that directly concatenate (not sum) feature maps from each encoder level to the corresponding decoder level. If the encoder outputs at strides $\{2, 4, 8, 16, 32\}$, the decoder has a corresponding series of upsampling steps; at each level, the upsampled decoder feature map is concatenated along the channel dimension with the matching encoder feature map, and a convolutional block processes the combined representation.

The concatenation mechanism allows the decoder to leverage both semantic context (from the deep, low-resolution encoder features) and spatial detail (from the shallow, high-resolution encoder features). This directly addresses the information bottleneck of the encoder: fine-grained spatial structure discarded by pooling operations is "short-circuited" around the bottleneck and reinjected at the decoder. Without skip connections, the decoder must reconstruct spatial detail entirely from the bottleneck representation, which inherently limits boundary precision.

The encoder-decoder pattern established by U-Net remains the dominant design principle in segmentation networks and is relevant to understanding HRNet's design philosophy: HRNet can be viewed as taking the skip-connection idea to its limit by maintaining the highest-resolution stream at full depth, rather than treating high-resolution information as supplementary to a low-resolution bottleneck.

### 2.1.3 Dilated Convolutions and Multi-Scale Context

Standard convolutional layers aggregate information from a spatial neighbourhood proportional to the kernel size. For a $3\times 3$ kernel, each output value depends on a $3\times 3$ region of the input; stacking $n$ such layers yields an effective receptive field of $(2n+1) \times (2n+1)$. For high-level semantic understanding, a model needs to integrate information from large spatial regions, but simply stacking many layers introduces depth (and the associated training difficulties) and, if the layers include pooling, reduces spatial resolution.

DeepLab [11] introduced *atrous* (dilated) convolutions, which expand the receptive field by inserting gaps between filter kernel elements. A convolution with dilation rate $r$ and kernel size $k$ has an effective receptive field of $(k + (k-1)(r-1))^2$ but still processes only $k^2$ positions — the same computational cost as a standard convolution. Atrous convolution therefore expands the receptive field without reducing resolution and without increasing parameter count, making it attractive for dense prediction.

Atrous Spatial Pyramid Pooling (ASPP), introduced in DeepLabv2 and refined in DeepLabv3, applies a bank of parallel dilated convolutions with different dilation rates (e.g. $r \in \{6, 12, 18\}$) plus a global average pooling branch. Each branch captures context at a different spatial scale: the small dilation rate responds to local detail; the large rate integrates information from distant parts of the image. Concatenating all branches gives the model access to a range of spatial scales from a single feature map layer. ASPP substantially improves performance on objects at multiple scales and is particularly relevant to defect segmentation, where defects can range in size by orders of magnitude within the same category.

### 2.1.4 The Locality Limitation

Despite the significant progress enabled by dilated convolutions and skip connections, the convolutional operation remains fundamentally local. Each output position aggregates information from a bounded spatial neighbourhood determined by the kernel size, dilation rate, and depth. Capturing correlations between distant image regions requires many successive layers, and even with dilation, the effective receptive field tends to be smaller than the theoretical maximum due to the concentration of gradient flow on the centre of the receptive field.

This locality limitation has practical consequences for defect segmentation: a model that can only examine a local neighbourhood may misclassify a pixel whose anomalous character depends on understanding the global surface pattern of the product. A bright region on a tile might be a contamination defect or simply a normal reflection; resolving this ambiguity may require consulting the overall surface texture across the image. Transformer architectures, described in the next section, address this by computing dependencies between all pairs of positions in a single operation.

---

## 2.2 The Transformer and Self-Attention

The Transformer [5], introduced for neural machine translation, replaced recurrent and convolutional sequence models with a purely attentional computation. The primary motivation was the failure of recurrent networks (LSTMs, GRUs) to efficiently capture long-range dependencies: in an LSTM, information at position $i$ must propagate through all intermediate hidden states to reach position $j \gg i$, incurring both sequential computation and the risk of vanishing or exploding gradients over long sequences. Self-attention eliminates this path dependency by computing dependencies directly between all pairs of positions in a single step.

### 2.2.1 Scaled Dot-Product Attention

Given an input sequence $X \in \mathbb{R}^{N \times d}$, three learned linear projections produce query, key, and value matrices:

$$Q = XW_Q, \quad K = XW_K, \quad V = XW_V$$

where $W_Q, W_K, W_V \in \mathbb{R}^{d \times d_k}$. The attention mechanism can be understood through a retrieval analogy: the query $q_i$ encodes what position $i$ is looking for; the key $k_j$ encodes what position $j$ has to offer; and the value $v_j$ is the information contributed by position $j$ if selected. The attention weight $\alpha_{ij}$ measures the compatibility between $q_i$ and $k_j$:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$$

The division by $\sqrt{d_k}$ is a temperature scaling that prevents the dot products from growing too large in magnitude. For large $d_k$, the dot products tend to have large variance, pushing the softmax toward a near-one-hot distribution with very small gradients. Scaling by $\sqrt{d_k}$ (the standard deviation of the dot product under the assumption that $Q$ and $K$ have unit-variance components) keeps the softmax in a range where gradients flow effectively. The output at each position is a weighted sum of value vectors, where the weights reflect the pairwise compatibility of queries and keys — and crucially, every position can attend to every other position, giving the model an unbounded effective receptive field in a single layer.

### 2.2.2 Multi-Head Attention

A single attention function aggregates the entire sequence into one weighted combination per position; multi-head attention runs $h$ attention functions in parallel with independently learned projections:

$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h) W_O$$
$$\text{head}_i = \text{Attention}(QW_Q^i,\; KW_K^i,\; VW_V^i)$$

where $W_O \in \mathbb{R}^{hd_v \times d}$ projects the concatenated head outputs back to the original dimension $d$. Different heads can learn to attend to different types of relationships simultaneously. In language models, one head may track syntactic dependencies while another captures semantic co-occurrences. In vision models, different heads attend to different spatial patterns: edges, texture statistics, object parts, or global layout. The multi-head mechanism therefore allows the model to simultaneously maintain multiple "views" of the input.

### 2.2.3 Transformer Block Structure

The full Transformer block combines multi-head attention with a position-wise feed-forward network (FFN), layer normalisation, and residual connections. In the pre-norm formulation (used by most modern Vision Transformers), layer normalisation precedes each sub-layer:

$$y = x + \text{MultiHead}(\text{LayerNorm}(x))$$
$$z = y + \text{FFN}(\text{LayerNorm}(y))$$

The FFN applies two linear transformations with a non-linearity (ReLU or GELU) between them:

$$\text{FFN}(x) = W_2 \cdot \sigma(W_1 x + b_1) + b_2$$

The FFN's role is complementary to attention: attention performs a linear aggregation of information across positions; the FFN provides a per-position non-linear transformation that allows the model to process the aggregated representation. Together they form the core computational pattern of the Transformer.

Layer normalisation, which normalises over the feature dimension (not the batch dimension), is essential for sequence models where batch sizes and sequence lengths are variable. Residual connections, originally motivated by the vanishing gradient problem in deep networks, are equally critical: they ensure that gradients can propagate through many layers during training by providing a direct path from output to input.

### 2.2.4 Positional Encodings

Self-attention is permutation-equivariant: the attention weights between any two positions depend only on their content (their query and key vectors), not on their relative positions in the sequence. To provide position awareness, positional encodings $PE \in \mathbb{R}^{N \times d}$ are added to the input embeddings before the first Transformer block. The original Transformer used fixed sinusoidal encodings:

$$PE_{(pos,\, 2i)} = \sin\!\left(\frac{pos}{10000^{2i/d}}\right), \quad PE_{(pos,\, 2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d}}\right)$$

where $pos$ is the position and $i$ ranges over half the feature dimension. Sinusoidal encodings allow the model to generalise to sequence lengths not seen during training (the encoding at any length can be computed analytically), but they are not learned and may not be optimal for a given task. Learned absolute positional embeddings are common in subsequent work; relative positional biases (used in Swin Transformer) directly encode the relative offset between pairs of positions and are added to the attention logits rather than the input.

SegFormer takes the most radical approach: it eliminates explicit positional encoding entirely, relying instead on the local structure of a depth-wise convolution in the FFN to implicitly encode positional information. This design choice and its consequences are discussed in Section 3.2.1.

---

## 2.3 From NLP to Vision Transformers

### 2.3.1 Vision Transformer (ViT)

Applying the Transformer directly to image pixels is computationally intractable. A $512\times 512$ image has $N = 262,144$ pixels; self-attention over $N$ positions has complexity $\mathcal{O}(N^2 d_k) \approx 6.9 \times 10^{10}$ operations per layer — several orders of magnitude beyond practical limits. The Vision Transformer (ViT) [6] addresses this by dividing the image into a grid of fixed-size non-overlapping patches (typically $16\times 16$ pixels) and treating each patch as a token. Each patch is flattened and projected to a $d$-dimensional embedding by a learned linear layer — a direct analogue of word embedding in NLP. For a $512\times 512$ image with $16\times 16$ patches, the sequence length is $N = 1{,}024$, reducing the quadratic complexity by a factor of $256^2 \approx 65{,}000$ relative to pixel-level attention.

A learnable \texttt{[CLS]} token is prepended to the patch sequence; its representation after the Transformer encoder is used as the image-level feature for a classification head. Learned 1D positional embeddings are added to every token (including \texttt{[CLS]}) to provide spatial awareness.

ViT demonstrated that, given sufficient pre-training data, pure attention models can match or exceed CNN performance on image classification: ViT-Huge pre-trained on JFT-300M (300 million images) achieved state-of-the-art on ImageNet. However, when trained only on ImageNet-1k (1.28 million images), ViT underperforms similarly sized ResNets by several percentage points.

### 2.3.2 Inductive Bias and Data Requirements

This performance gap reflects the difference in inductive biases between CNNs and ViT. A CNN builds in translation equivariance (a kernel trained to detect an edge detects it at any position) and local connectivity (each output pixel depends on a local neighbourhood), which are strong geometric priors for natural images. These priors allow CNNs to generalise well from a relatively small training set because the model does not need to discover spatial regularities from data — they are encoded in the architecture.

ViT, lacking these built-in priors, must learn from scratch that images have local structure and translation-invariant patterns. This requires far more data. On JFT-300M, ViT has enough examples to learn these regularities; on ImageNet-1k alone, it does not. This inductive bias distinction is directly relevant to the defect segmentation task: MVTec AD provides only 60–391 normal training images per category, with a small number of defective images on top of that. The question of whether ViT-derived architectures generalise adequately from such small datasets — or whether CNN inductive biases provide a decisive advantage — is one of the central empirical questions of this thesis.

### 2.3.3 Dense Prediction Limitations of ViT

Beyond the data requirement, plain ViT has two structural limitations for semantic segmentation. First, it produces a single-scale feature map at $H/16 \times W/16$ (the patch resolution), requiring $16\times$ upsampling to reach the original resolution, which discards significant spatial detail. Second, the single-scale output does not naturally support FPN-style multi-scale feature fusion, which is important for detecting objects and defects at different scales. These limitations motivate hierarchical Vision Transformers.

### 2.3.4 Swin Transformer

The Swin Transformer [12] addresses ViT's quadratic complexity and single-scale output through two innovations: shifted window attention and a hierarchical feature pyramid.

Standard self-attention over $N$ tokens has $\mathcal{O}(N^2)$ complexity. Swin restricts attention to local non-overlapping windows of fixed size $M \times M$ (typically $M = 7$ tokens), resulting in $\mathcal{O}(N M^2)$ complexity — linear in $N$ for fixed $M$. This is a fundamental trade-off: global receptive field is sacrificed for computational efficiency.

Cross-window information flow is achieved by *shifting* the window partition by $(\lfloor M/2 \rfloor, \lfloor M/2 \rfloor)$ in alternating layers. Alternating regular and shifted windows means that two tokens in different windows in one layer can be in the same window in the next layer, enabling indirect cross-window communication without computing global attention. Swin also uses a relative positional bias added to the attention logits, which encodes the relative spatial offset between query and key tokens within a window.

Swin's hierarchical architecture produces a four-stage feature pyramid at strides $\{4, 8, 16, 32\}$ by progressively merging patches (halving spatial resolution and doubling channels at each stage transition). This makes Swin a near-drop-in CNN backbone replacement for FPN-based detectors and segmentation models, and it achieved state-of-the-art results on detection and segmentation benchmarks at the time of its introduction.

### 2.3.5 Pyramid Vision Transformer

PVT [13] similarly produces multi-scale features through progressive patch merging. Its key innovation is *spatial reduction attention* (SRA), which reduces the key and value matrices spatially by pooling before computing attention, lowering the effective sequence length. This mechanism is the direct predecessor of SegFormer's efficient attention (Section 3.2.1), which generalises SRA through a learned projection rather than pooling.

---

## 2.4 Anomaly Detection in Manufacturing

### 2.4.1 Problem Formulation

Industrial anomaly detection is defined by a strong asymmetry in the training data: defect-free (normal) samples are abundant — a well-functioning production line produces them continuously — while anomalous (defective) samples are rare by design. The task can be decomposed into *anomaly classification* (image-level: does this image contain a defect?) and *anomaly localisation* (pixel-level: where is the defect?). This thesis focuses exclusively on localisation, treating it as a supervised binary segmentation problem.

### 2.4.2 Unsupervised Anomaly Detection

The dominant paradigm in industrial anomaly detection is unsupervised or one-class learning, which trains exclusively on normal samples. Several strategies are in common use:

**Reconstruction-based methods** train a generative model — typically an autoencoder or normalising flow — on normal images and use the reconstruction error as a per-pixel anomaly score at test time. The intuition is that a model trained only on normal images will reconstruct them accurately but fail to accurately reconstruct anomalous images, producing high error at defect pixels. A fundamental tension in this approach is the capacity trade-off: if the generative model is too powerful, it may reconstruct anomalous inputs accurately, yielding low anomaly scores for defects; if too weak, reconstruction errors are noisy and poorly localised. Memory-augmented autoencoders [14] address this by constraining the decoder to retrieve from a compact memory bank of normal feature prototypes, preventing the model from "memorising" anomalous patterns during the encode-decode cycle.

**Feature-space methods** bypass reconstruction and model the distribution of features extracted from a pre-trained encoder in the normal training set. PatchCore [15] extracts dense patch-level features from a WideResNet-50 backbone at two intermediate layers, stores a coreset of representative feature vectors selected by greedy coreset subsampling (maximising the minimum distance between selected and unselected samples), and at test time assigns each patch an anomaly score equal to its distance to the nearest coreset neighbour. This approach exploits the fact that pre-trained deep features are already semantically meaningful representations of surface appearance, making the distance in feature space a reliable proxy for normality. PatchCore achieves near-perfect pixel-level AUROC on multiple MVTec AD categories without any anomalous training data.

**Student-teacher methods** [16] train a student network to mimic the output of a pre-trained teacher on normal images. At test time, regions where student and teacher outputs diverge are flagged as anomalous. The assumption is that the student, having learned only the teacher's normal-image representations, will produce a large discrepancy on anomalous inputs.

**Synthetic anomaly methods** such as DRAEM [17] blur the supervised/unsupervised boundary by generating pseudo-anomalous training images synthetically. DRAEM blends randomly selected texture patches (from the DTD texture dataset [—]) into normal images using masks generated by Perlin noise, creating image pairs (synthetic anomaly, reconstruction target). A discriminative segmentation sub-network is trained to segment these synthetic defects. At test time, the discriminative network localises real defects. No real anomalous data is required, but the discriminative component is trained explicitly on segmentation-style supervision.

### 2.4.3 Supervised Defect Segmentation

When labelled anomalous images and pixel-level ground-truth masks are available — as in MVTec AD — the problem reduces to standard binary semantic segmentation. This is the approach taken in this thesis. The advantages of supervised segmentation over unsupervised methods include:

- **Direct objective optimisation.** A supervised model optimises segmentation metrics (IoU, Dice) directly; unsupervised methods optimise surrogate objectives (reconstruction error, feature distance) that are only indirectly related to localisation quality.
- **Defect-specific learning.** The model can learn the specific visual characteristics of each defect type in the training data — shape, colour, texture, location — potentially achieving higher localisation precision for those defect types.
- **Well-calibrated probability outputs.** Supervised training with cross-entropy loss produces well-calibrated probability maps, suitable for downstream threshold selection and decision-making.

The primary disadvantage is the annotation cost: pixel-level defect labelling requires domain expert knowledge and is time-consuming. For MVTec AD, annotations were produced by domain specialists; in an industrial deployment, this effort must be repeated for each new product category and each new defect type.

### 2.4.4 Challenges in MVTec AD

Several characteristics of MVTec AD make defect segmentation particularly challenging:

**Extreme class imbalance.** Defective pixels typically occupy only 1–10 % of the image area. A classifier that predicts background everywhere achieves pixel accuracy above 90 % while detecting nothing. This makes pixel accuracy a useless metric and motivates class-imbalance-aware training strategies, discussed in Section 4.3.1.

**Texture heterogeneity.** Texture categories (carpet, wood, leather, tile, grid) do not have rigid structure. The *normal* class is itself highly variable: wood grain, carpet weave patterns, and leather surface textures exhibit complex, irregular appearance that varies from image to image. A defect must be identified as a local disruption to these texture statistics rather than as a specific shape, requiring the model to develop sensitivity to statistical regularity — a fundamentally different challenge from detecting a missing component in an object category.

**Scale and morphology diversity.** Within a single category, defect regions vary enormously in size and shape: from hairline scratches covering a thin line of pixels to large contamination regions covering 20 % of the image. Across categories, defect types range from macroscopic deformations (a bent wire in the cable category) to microscopic surface marks (a thread defect in the screw category). A single model trained per category must generalise across this diversity.

**Small training sets.** The number of defective images per category in MVTec AD is limited by the dataset's design: it was constructed for unsupervised methods, and the test sets are the primary source of labelled anomalies. The supervised training regime in this thesis re-allocates a fraction of these labelled images to training and validation, leaving the remainder for testing — but the resulting training sets are still small (tens to low hundreds of images), which stresses the generalisation of data-hungry deep learning models.

---

## 2.5 Related Work

### 2.5.1 Unsupervised Methods on MVTec AD

**PatchCore [15]** is the strongest unsupervised baseline on MVTec AD as of the time of writing. It achieves a mean pixel-level AUROC of 98.1 % by exploiting the rich representational capacity of a WideResNet-50-2 pre-trained on ImageNet. The coreset subsampling step ensures that the stored feature bank is compact and covers the distribution of normal patches without redundancy. PatchCore's performance sets an important reference point: the supervised models in this thesis benefit from direct optimisation on defect labels, but they must ultimately be justified against a baseline that requires no anomalous training data at all.

**DRAEM [17]** achieves competitive localisation with a training approach that is strictly unsupervised with respect to real anomalies. Its core insight is that a discriminative segmentation head trained on synthetic defects generalises to real defects at test time, provided the synthetic generation process produces sufficiently diverse and realistic pseudo-anomalies. DRAEM demonstrates that the gap between supervised and unsupervised performance may be smaller than expected when the supervised model is trained on only a handful of real defective images.

**PaDiM [19]** models each spatial position in the feature pyramid as a multivariate Gaussian distribution fitted to the training-set normal feature embeddings. At test time, the Mahalanobis distance from the test feature to the position's distribution is the anomaly score. PaDiM's per-position modelling is particularly effective for products with position-dependent appearance (e.g. a pharmaceutical capsule whose ends always appear at specific image coordinates), but less so for products where defects can appear anywhere and normal appearance varies across positions.

### 2.5.2 Zero-Shot and Few-Shot Methods

**WinCLIP [20]** applies CLIP to anomaly detection through a sliding-window approach: patch features are compared against text descriptions of normal and anomalous states ("a photo of a good [product]" vs "a photo of a [product] with a scratch"). This enables zero-shot anomaly detection without any product-specific training. While WinCLIP performance is currently below dedicated methods, it establishes the feasibility of leveraging vision-language pre-training for industrial inspection and is a significant direction for future work, particularly for new product categories that lack labelled training data.

### 2.5.3 Transformer Segmentation Architectures

**SETR [21]** was among the first works to apply ViT directly to semantic segmentation, replacing the CNN backbone of typical segmentation models with a ViT-Large encoder (~307M parameters). SETR demonstrated competitive performance on ADE20K and Cityscapes, establishing the viability of Transformer encoders for dense prediction. However, its ViT-Large backbone is substantially larger than the encoder used by SegFormer (MiT-B2, ~21M), and its single-scale output requires a dedicated upsampling decoder. SETR demonstrated the concept; SegFormer refines the engineering.

**Mask2Former [22]** introduced a universal segmentation framework in which a masked-attention Transformer iteratively refines a set of learned object queries, each predicting a binary mask and a class label. It achieved state-of-the-art on panoptic, instance, and semantic segmentation benchmarks simultaneously. For defect segmentation, the instance-aware formulation of Mask2Former is not naturally suited: MVTec AD defects are not individual object instances but arbitrary connected regions, and instance-level segmentation adds complexity without benefit.

### 2.5.4 HRNet and OCR in Context

HRNet [8] achieved top results on Cityscapes and ADE20K at the time of its introduction by maintaining high-resolution feature maps throughout. Combined with OCR [9], the HRNet+OCR model became a strong convolutional baseline for semantic segmentation. Subsequent Transformer-based methods (SegFormer, Swin) typically match or exceed HRNet+OCR on large multi-class benchmarks, where the amount of training data is sufficient for Transformers to learn spatial regularities. Whether this advantage persists on the small-data, binary segmentation setting of MVTec AD is the empirical question addressed in Chapter 5.
