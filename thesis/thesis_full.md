# Chapter 1 — Introduction

## 1.1 Context and Motivation

Manufacturing quality control is a multi-billion-dollar challenge facing virtually every sector of industrial production, from consumer electronics and automotive components to pharmaceuticals and food packaging. Surface defects — scratches, dents, holes, cracks, contamination, missing components — can lead to product failure in the field, safety hazards, costly recalls, and reputational damage. Detecting these defects before a product leaves the production line is therefore not merely an operational concern but a critical engineering requirement.

For decades, this task was entrusted to human inspectors performing visual checks on individual items as they passed along the production line. Human inspection is flexible and requires no upfront engineering: an experienced inspector can identify a novel defect type without recalibration. However, it does not scale. Human attention degrades under repetitive conditions, inspection speed is bounded by human reaction time, and maintaining consistent judgment across shifts and inspectors introduces variance that is difficult to control. At high production volumes — millions of units per day in modern semiconductor or consumer goods fabrication — manual inspection is simply not feasible.

Automated visual inspection using classical machine vision provided a partial solution. Rule-based systems combine structured lighting, calibrated cameras, and hand-crafted feature detectors (edge filters, template matching, histogram thresholding) to flag deviations from a reference image. These systems can operate at line speed and are highly deterministic, but they require careful per-product, per-defect engineering and are brittle to changes in ambient conditions, product variation, or defect type. Adding a new defect category to a rule-based system may require weeks of recalibration by a specialist.

The advent of deep learning fundamentally changed the economics of automated inspection. Convolutional neural networks (CNNs) demonstrated that visual feature hierarchies — from low-level edges and textures to high-level object parts and shapes — can be learned directly from labelled examples, with no hand-crafted feature engineering [1][2]. This learning-based approach generalises to new defect types as long as labelled training data is available, and it can be updated simply by fine-tuning on new examples rather than redesigned from scratch.

Applied to the problem of defect *localisation*, CNN-based semantic segmentation architectures produce dense, pixel-wise predictions: each pixel of the image is classified as either normal or defective, yielding a precise spatial map of where the defect is, not merely whether a defect is present. Fully Convolutional Networks [3] established the viability of end-to-end pixel classification learning; U-Net [4] introduced the encoder-decoder structure with skip connections that allows fine-grained spatial detail to be preserved despite the progressive downsampling of the encoder. These architectures and their successors have since become the standard approach for medical image segmentation and, increasingly, for industrial defect segmentation.

However, manufacturing defects present specific challenges that strain even modern CNN designs. First, defects are *rare events* in the training data: a well-functioning production line produces very few anomalous items, and annotating each defect at the pixel level is labour-intensive. A training dataset for a single product category may contain only a few hundred defective images, distributed across multiple defect types. This scarcity limits the capacity of data-hungry deep learning models to generalise reliably.

Second, defects exhibit *extreme visual variety*. Consider the MVTec AD dataset [10], the benchmark used in this thesis: the hazelnut category alone includes four distinct defect types (cut, hole, print, crack), each manifesting at arbitrary position, scale, and orientation. Across the 15 categories of the dataset, 73 distinct defect types are documented. A model that learns to detect a specific type of hole in a bottle may not transfer to a different hole morphology, let alone to a scratch on a metal nut.

Third, and perhaps most subtly, many defects can only be correctly identified through *global context*. A bright patch on the surface of a tile may be a contamination defect or simply a part of the tile's normal high-gloss finish; distinguishing the two requires understanding the overall surface pattern of the product. Standard convolutional layers compute each output position from a bounded neighbourhood determined by the kernel size and network depth. Enlarging the receptive field requires either very deep networks (slow training, risk of vanishing gradients) or dilated convolutions, which expand the receptive field but do so in a fixed, non-adaptive way.

Transformer architectures [5], originally developed for natural language processing, address the receptive-field problem through the self-attention mechanism: every output position is computed as a weighted combination of all input positions, giving the model an unbounded effective receptive field in a single layer. Vision Transformers (ViT) [6] demonstrated that this mechanism, applied to sequences of image patches, yields competitive image classifiers — and, with hierarchical modifications, competitive segmentation models. SegFormer [7] is one such hierarchical Transformer segmentation model: it combines a multi-scale Transformer encoder with a lightweight MLP decoder, achieving strong segmentation accuracy at a fraction of the parameter count of earlier ViT-based models.

At the same time, the purely convolutional approach has continued to advance. HRNet [8] proposes an architectural solution to the receptive-field vs. resolution trade-off that is orthogonal to attention: rather than widening the receptive field, it avoids shrinking the spatial resolution in the first place. HRNet maintains parallel high-resolution and low-resolution feature streams throughout the entire network, fusing them repeatedly across stages. The result is a set of features that are simultaneously semantically rich (from the low-resolution stream) and spatially precise (from the high-resolution stream). The Object-Contextual Representations (OCR) module [9] further augments HRNet's output by aggregating each pixel's representation with the representations of its probable object regions — a soft, class-level analogue of attention.

The competition between these two paradigms — Transformer-based global attention versus maintained-resolution convolutional networks — is an active research question in semantic segmentation, and its answer is expected to depend on the nature of the task and the amount of available training data. On large, diverse benchmarks like Cityscapes [–] or ADE20K [–], the two approaches perform comparably, with Transformers often pulling ahead when pre-trained on larger datasets. On a specialised, small-data benchmark like MVTec AD, the outcome is less clear: the stronger inductive biases of CNNs may provide an advantage when training data is limited, or the global context of Transformers may prove decisive for discriminating subtle surface anomalies.

This thesis empirically investigates this question by training and evaluating both models under identical conditions on all 15 categories of MVTec AD, using a common training pipeline, consistent evaluation metrics, and a systematic computational benchmarking protocol. The goal is not merely to declare one architecture superior, but to characterise the trade-offs — in accuracy, computational cost, and deployment complexity — that a practitioner must weigh when choosing a segmentation backbone for an industrial defect inspection system.

A secondary contribution of this thesis is the design and implementation of a complete, production-oriented inference pipeline that wraps the trained models. Rather than evaluating the models in isolation, they are integrated into a system that includes a lightweight category router, a memory-efficient model manager, a FastAPI REST service, and a Docker container. This end-to-end system demonstrates that the research-level question of model comparison is inseparable from the engineering-level question of practical deployability.

## 1.2 Problem Statement and Research Questions

The central problem addressed in this thesis is stated as follows:

> *Given an image of an industrial product from the MVTec AD benchmark, can a deep learning segmentation system reliably localise defective regions at the pixel level — across all 15 product categories — while remaining computationally feasible for deployment in a real inspection context?*

This problem is decomposed into three specific research questions that structure the experimental design and the interpretation of results.

**RQ1 — Segmentation Accuracy.** Does SegFormer-B2 achieve higher pixel-level defect segmentation accuracy than HRNet-W48+OCR on MVTec AD, as measured by Intersection over Union (IoU), Dice coefficient, and the threshold-free AU-PRO metric defined in the MVTec official evaluation protocol?

This question is the primary empirical focus. Accuracy is measured at two levels: at a fixed decision threshold (to assess peak performance under the standard operating condition) and threshold-free (to assess the quality of the predicted probability maps independently of any particular threshold, which is more relevant when the decision threshold must be calibrated per application). Both models are evaluated across all 15 categories, and per-category results are examined alongside aggregate means to identify product types where one architecture has a systematic advantage.

**RQ2 — Computational Trade-off.** What are the differences in parameter count, floating-point operations (FLOPs), inference latency, and peak GPU memory between the two models, and how do these costs relate to the observed accuracy differences?

Accuracy alone is insufficient for deployment decisions. A model that achieves 2% higher IoU at the cost of 3× higher latency and 4× more GPU memory may be unsuitable for a real-time inspection line or for a system with limited hardware resources. This question characterises the full cost-benefit profile of each architecture and explores whether the accuracy-efficiency trade-off is favourable for the intended deployment context.

**RQ3 — Deployability.** Can both models be integrated into a unified, category-aware inference pipeline served via a REST API and containerised with Docker, and what design decisions are required to make this integration practical?

This question shifts from empirical evaluation to systems design. Both models are trained separately per category, resulting in 30 model checkpoints. Serving them efficiently — without loading all 30 models into GPU memory simultaneously, and without requiring the caller to know in advance which product category they are inspecting — requires non-trivial design choices. RQ3 examines these choices and evaluates the resulting system in terms of its software architecture and operational characteristics.

## 1.3 Thesis Structure

The remainder of this thesis is organised as follows.

**Chapter 2 — Background** provides the theoretical foundations required to follow the architectural descriptions and experimental analysis. It begins with a concise review of CNN-based semantic segmentation — from Fully Convolutional Networks to encoder-decoder architectures and dilated convolutions — focusing on the design principles relevant to understanding why HRNet takes the approach it does. It then introduces the Transformer and self-attention mechanism from first principles, covering the scaled dot-product attention formula, multi-head attention, and the feed-forward sublayer. The adaptation of Transformers to vision (ViT patch embeddings, positional encoding, hierarchical variants such as Swin and PVT) is discussed with emphasis on the limitations that SegFormer's design specifically addresses. The chapter closes with a discussion of anomaly detection in manufacturing — the distinction between supervised and unsupervised approaches, the specific challenges of defect segmentation on small datasets, and a survey of the most relevant related work.

**Chapter 3 — The Two Models** presents HRNet+OCR and SegFormer in technical detail. For HRNet, the chapter describes the parallel multi-resolution branch structure, the repeated multi-scale fusion mechanism, and the OCR context aggregation module, including the mathematical formulation of the OCR attention. For SegFormer, it describes the Mix Transformer (MiT) encoder — efficient self-attention via sequence reduction, the Mix-FFN with depth-wise convolution, and the absence of positional encoding — followed by the lightweight MLP decoder and its multi-scale feature aggregation strategy. The chapter concludes with a direct side-by-side comparison of the two architectures on the dimensions most relevant to the defect segmentation task: inductive biases, receptive field, parameter count, computational complexity, and expected data requirements.

**Chapter 4 — Dataset and Methodology** describes MVTec AD in detail (category statistics, defect types, annotation format), and then specifies the complete experimental methodology: the data preparation and split strategy, the augmentation pipeline, the combined Cross-Entropy + Dice loss function and its rationale for class-imbalanced segmentation, the optimiser and learning rate schedule configurations for each model, and the hardware setup used for training. The evaluation metrics are formally defined — IoU, Dice, Precision, Recall, AU-PRO, and AU-ROC — and the computational benchmarking protocol is described.

**Chapter 5 — Results** presents the experimental outcomes of the comparison. Quantitative results are reported per-category and in aggregate for all segmentation and anomaly detection metrics, and the computational benchmarks are tabulated and visualised. Qualitative examples of predicted segmentation masks are shown for representative success and failure cases, and the results are interpreted in relation to RQ1 and RQ2.

**Chapter 6 — Inference Pipeline** documents the software architecture of the end-to-end inspection system. It describes the category router (MobileNetV3-Small classifier with confidence thresholding), the lazy-loading model manager with LRU caching, and the Inspector class that orchestrates the full inference flow from raw image to structured result. Design decisions — particularly around memory management and error handling — are explained and justified.

**Chapter 7 — API and Deployment** describes the FastAPI REST service that wraps the inference pipeline and the Docker containerisation strategy. The three endpoints (`POST /inspect`, `GET /health`, `GET /models`) are specified, the lifespan management pattern for GPU resource initialisation is explained, and the Docker configuration — base image choice, model volume mounting, environment variable management, and GPU device access — is described in detail.

**Chapter 8 — Conclusion** returns to the three research questions and summarises the findings, discusses the limitations of the current approach (supervised data requirements, per-category model scaling, fixed input resolution), and identifies concrete directions for future work, including unsupervised baseline comparison, few-shot adaptation, and post-training quantisation for edge deployment.


---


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


---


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


---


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


---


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


---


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


---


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


---


# Chapter 8 — Conclusion

## 8.1 Summary of Findings

This thesis set out to compare two families of deep learning segmentation architectures — Transformer-based (SegFormer-B2) and high-resolution convolutional (HRNet-W48+OCR) — on the task of pixel-level defect localisation across all 15 categories of the MVTec AD benchmark, and to integrate the trained models into a deployable inspection system. Three research questions were defined at the outset.

**RQ1 — Segmentation Accuracy.**

[TBD — complete after Ch5 results are available. The following structure will be used:]

The primary finding is [which model achieved higher mean IoU and AU-PRO across the 15 MVTec categories, and by what margin]. At the fixed operating threshold (0.5 predicted probability), [model X] achieved a mean defect-class IoU of [Y]% versus [Z]% for [model Y], a difference of [ΔY] percentage points that [is / is not] statistically significant by the Wilcoxon signed-rank test (p [< / >] 0.05). On the threshold-free AU-PRO metric — which evaluates the quality of the entire probability map and weights each defect region equally regardless of size — the ordering [confirms / reverses / refines] the IoU ranking: [model X] achieves a mean AU-PRO of [Y] versus [Z] for [model Y].

The per-category breakdown reveals [pattern]. Categories with regular, repeating surface texture (carpet, grid, tile) [favour / do not clearly favour] SegFormer-B2, consistent with the hypothesis that global self-attention is beneficial for distinguishing statistically unusual patches from a repetitive background. Categories with geometrically precise, small defects (screw, capsule, transistor) [favour / do not clearly favour] HRNet-W48+OCR, consistent with the expectation that maintained high-resolution feature maps preserve fine spatial detail. [Exceptions to these hypotheses are noted and interpreted.]

**RQ2 — Computational Trade-off.**

SegFormer-B2 has [28M / actual] parameters compared to HRNet-W48+OCR's [estimated ~66M / actual] parameters, a ratio of approximately [X:1]. In terms of FLOPs at $512 \times 512$ resolution, SegFormer-B2 requires [Y] GFLOPs versus [Z] GFLOPs for HRNet-W48+OCR. Median inference latency on the A100 GPU is [A] ms for SegFormer-B2 and [B] ms for HRNet-W48+OCR, and peak GPU memory during inference is [C] MB versus [D] MB respectively.

[TBD — characterise whether the accuracy-per-parameter and accuracy-per-millisecond ratios favour one architecture. The key engineering conclusion is whether the more accurate model's additional computational cost is proportionate to its accuracy gain, or whether one model lies on the Pareto frontier of the accuracy-efficiency trade-off.]

**RQ3 — Deployability.**

Both models were successfully integrated into the unified inference pipeline described in Chapter 6. The category router (MobileNetV3-Small) correctly identifies the product category from the input image and selects the appropriate checkpoint, eliminating the need for callers to specify the category in the common case. The LRU-cached model manager limits simultaneous GPU memory occupancy to at most three model copies, making the system feasible on hardware with constrained VRAM. The FastAPI REST service (Chapter 7) exposes a simple multipart upload interface and returns structured JSON responses including a base64-encoded defect mask at the original image resolution. The Docker container encapsulates all runtime dependencies while keeping model weights outside the image, allowing checkpoint updates without container rebuilds.

---

## 8.2 Limitations and Future Work

### 8.2.1 Limitations

**Supervised training requires anomalous data.** Both models are trained on pixel-labelled defect images. This requirement is at odds with the economic reality of industrial inspection: production lines are engineered to minimise defects, so defective samples are rare, and labelling each defect at the pixel level is expensive and requires domain expertise. The MVTec AD dataset, with approximately 80 defective images per category, is already more abundant than many real deployment scenarios. For product categories where fewer than a few dozen labelled defects are available, the models presented in this thesis may not generalise reliably. Unsupervised and semi-supervised approaches — which train only on defect-free images and detect anomalies at inference time — do not have this data requirement and should be considered as the primary approach when anomaly labels are scarce.

**Per-category model architecture.** This thesis trains one model per category (30 models in total: 2 architectures × 15 categories). Each model is specialised to the visual appearance and defect types of its category, which is beneficial for accuracy but creates a linear scaling problem: adding a new product category requires a new training run, a new checkpoint, and a new configuration file. For an industrial system that must handle dozens or hundreds of product families, this per-category approach is operationally impractical. A unified multi-category model — or a model that can be adapted to a new category with a small number of labelled examples (few-shot learning) — would be more scalable. Few-shot segmentation methods based on prototype learning or meta-learning are a natural candidate, though they typically sacrifice some peak accuracy compared to fully supervised per-category models.

**Fixed input resolution.** Both models are trained at $512 \times 512$ px. High-resolution inputs — such as the $4096 \times 4096$ px images produced by industrial line-scan cameras — are downsampled to this resolution before inference, potentially discarding fine-grained detail that is critical for detecting micron-scale defects. Two mitigations are possible: tile-based inference, where the high-resolution image is divided into overlapping $512 \times 512$ patches, each processed independently, with predictions stitched back together; or higher-resolution training, which requires proportionally more GPU memory (memory scales quadratically with resolution for SegFormer due to self-attention, and linearly for HRNet+OCR). Neither approach was pursued in this thesis because MVTec AD images are already at a resolution (700–1024 px) where downsampling to 512 px causes minimal information loss, but both would be necessary for higher-resolution industrial use cases.

**Single-GPU evaluation and A100-specific latency.** All training and benchmarking experiments are conducted on a single NVIDIA A100 80 GB GPU (Google Colab A100 access). The A100 is one of the most powerful training GPUs available, and its latency figures are not representative of the inference-class hardware typically deployed in edge industrial systems — for example, the NVIDIA T4 (16 GB, Turing architecture), the Jetson AGX Orin (64 GB unified memory, Ampere architecture), or the NVIDIA Orin NX (16 GB). Architectural differences (tensor core throughput, memory bandwidth, cache hierarchy) mean that relative latency rankings between SegFormer-B2 and HRNet-W48+OCR may differ on different hardware. In particular, HRNet+OCR's repeated multi-scale feature exchange involves many small operations that can be bandwidth-bound on lower-end GPUs, while SegFormer's matrix multiplications (in self-attention) are highly amenable to tensor core acceleration on any NVIDIA Ampere or later GPU. Validating latency results on the target deployment hardware is therefore an important step before making deployment decisions based on this thesis's benchmark numbers.

**No online hard example mining.** The training setup uses a fixed combined Cross-Entropy and Dice loss applied uniformly to all pixels. For categories with very small defects — the defect regions in the screw and capsule categories sometimes cover fewer than 0.5% of pixels — gradient updates are dominated by correctly classified background pixels, and the model may converge to a solution that ignores rare defective pixels to minimise overall loss. Online Hard Example Mining (OHEM), which reweights the loss to focus on the highest-loss pixels in each mini-batch, is a well-established technique for this type of extreme class imbalance and was not explored in this thesis. Focal loss, originally developed for object detection, offers a differentiable alternative to OHEM by down-weighting easy examples via a modulating factor $(1 - p_t)^\gamma$. Either technique could improve performance specifically on the smallest-defect categories.

**No test-time augmentation.** Predictions are computed from a single forward pass on the resized image. Test-time augmentation (TTA) — averaging predictions over a set of transformed versions of the input (horizontal/vertical flips, rotations, scale jitter) — can improve accuracy by reducing the variance of the predicted probability map, particularly for defects that are rare in the training set and whose orientation or scale may not match any training example exactly. TTA increases inference latency linearly with the number of augmentations, but even two to four augmentations can meaningfully improve AU-PRO at a modest latency cost.

---

### 8.2.2 Future Work

**Unsupervised and semi-supervised baselines.** The most directly relevant extension is a controlled comparison of the supervised SegFormer-B2 and HRNet-W48+OCR models against state-of-the-art unsupervised anomaly detection methods on the same MVTec AD evaluation protocol. Methods such as PatchCore [15] (which builds a coreset of normal feature vectors from a pre-trained backbone and scores test images by their distance to the nearest normal feature), PaDiM [19] (which fits a multivariate Gaussian to normal features at each spatial position), and DRAEM [17] (which trains a discriminative reconstruction model on synthetically corrupted normal images) represent the current unsupervised state of the art and have published results on MVTec AD. The key research question is: how much accuracy does supervised training with ground-truth pixel labels add over unsupervised methods, and is this gain sufficient to justify the labelling cost? The answer will depend on the category and defect type, and is likely to show that supervised methods have a larger advantage for structurally complex defects while unsupervised methods are competitive for texture anomalies.

**SegFormer scaling study.** SegFormer's MiT encoder family spans six variants from B0 (3.7 M parameters) to B5 (82 M parameters). This thesis uses B2 as a representative mid-scale variant and benchmarks B5 for maximum accuracy. A full scaling study — training and evaluating all six variants under identical conditions on MVTec AD — would characterise the accuracy-efficiency frontier of the Transformer family more precisely and provide guidance on which variant is optimal for a given hardware budget. Of particular interest is the B0 variant, which at 3.7 M parameters and very low latency could be suitable for edge deployment, and the question of whether the accuracy gap between B0 and B2 is large enough to justify B2's additional cost.

**Domain adaptation and robustness to distribution shift.** MVTec AD images are captured under controlled, standardised lighting conditions with consistent camera placement. Real manufacturing environments introduce illumination variation (specular highlights, shadows, changes in ambient lighting across shifts), lens distortion, camera noise (sensor noise, JPEG compression artefacts), and slight perspective changes due to vibration or belt jitter. The models trained on MVTec AD are likely to experience accuracy degradation when deployed in these conditions. Studying robustness through synthetic corruption benchmarks (Gaussian noise, brightness jitter, blur, compression) would quantify this degradation, and domain adaptation techniques — test-time adaptation, style transfer-based data augmentation, or feature normalisation — could mitigate it without requiring a full re-training on the new domain.

**Multi-class defect segmentation.** The current formulation predicts a binary mask (background vs. any defect). MVTec AD annotations, however, include a defect type label for each annotation (e.g. for hazelnut: cut, hole, print, crack). Extending to multi-class segmentation — one output channel per defect type, or a hierarchical binary/multi-class head — would provide richer inspection output, enabling the system to not only localise defects but categorise them. This is directly actionable for industrial control: different defect types typically have different repair procedures, rejection criteria, and root causes in the production process. The main challenge is that multi-class segmentation requires more labelled data per defect type, and some defect types in MVTec AD have very few examples (fewer than 10 defective images for rare subtypes). Multi-class training is therefore more sensitive to class imbalance than binary training.

**Post-training quantisation and model compression.** For deployment on edge GPU hardware with constrained power budgets (Jetson platform, NVIDIA Orin), post-training quantisation (PTQ) to INT8 or FP16 can substantially reduce model size and inference latency. PyTorch's `torch.quantization` module and NVIDIA's TensorRT provide toolchains for this. FP16 (half precision) is straightforward for both architectures and typically recovers full FP32 accuracy on GPU hardware with native FP16 tensor cores. INT8 quantisation is more aggressive — it reduces memory by 4× and can halve latency — but requires calibration on a representative dataset to set quantisation ranges, and accuracy degradation on the least common defect types must be carefully validated. For SegFormer-B2 specifically, quantisation of the attention layers (which involve matrix multiplications of quantised Q/K/V tensors) has been studied in the NLP literature and shown to be feasible with minimal accuracy loss, making SegFormer a promising candidate for INT8 deployment.

**Confidence calibration.** The models' predicted probability maps are used both for thresholding (to produce binary masks) and, in aggregate, for the AU-PRO and AU-ROC metrics. Well-calibrated probabilities — where a predicted probability of 0.7 truly corresponds to a 70% chance of a defect — are important for setting decision thresholds in deployment. Neural networks trained with cross-entropy are known to be overconfident: they tend to produce probabilities close to 0 or 1 even for uncertain predictions. Temperature scaling — a post-training calibration technique that divides the logits by a learned scalar before the softmax — is a simple and effective method to improve calibration without affecting accuracy. Calibrated probabilities would make the confidence threshold in the `Inspector` more interpretable and allow it to be set based on a target precision-recall point rather than by trial and error.

---

## 8.3 Closing Remarks

The empirical comparison at the core of this thesis contributes a data point to an active debate in computer vision: whether Transformer-based global attention or maintained-resolution convolutional networks is the better architectural prior for dense prediction tasks on small, specialised datasets. The broader literature has established that on large, diverse benchmarks, the two approaches converge in accuracy as dataset size grows — Transformers benefit disproportionately from large-scale pre-training, while CNNs rely more on their spatial inductive biases. MVTec AD is a deliberately constrained benchmark: small per-category datasets, highly structured product appearances, and a very low frequency of anomalous examples. Whether this constraint favours the inductive biases of CNNs or the global context modelling of Transformers is a question that this thesis addresses empirically rather than resolving theoretically.

Beyond the architectural comparison, the secondary contribution — the end-to-end deployable inspection pipeline — illustrates a principle that is sometimes underemphasised in academic machine learning work: the engineering effort required to translate a trained model into a reliable system is comparable to the research effort required to train it. Category routing, model lifecycle management, REST interface design, containerisation, and operational monitoring are not afterthoughts; they determine whether a model that achieves good benchmark numbers is ever used in practice. The pipeline presented in this thesis is intentionally minimal — a foundation rather than a finished product — but it demonstrates that these engineering concerns can be addressed systematically and without sacrificing the flexibility to swap model architectures or update checkpoints as research progresses.


---


# References

All references use IEEE numbered citation style. In the main text, citations appear as `[N]`.

---

[1] A. Krizhevsky, I. Sutskever, and G. E. Hinton, "ImageNet Classification with Deep Convolutional Neural Networks," in *Advances in Neural Information Processing Systems*, vol. 25, 2012.

[2] K. Simonyan and A. Zisserman, "Very Deep Convolutional Networks for Large-Scale Image Recognition," in *International Conference on Learning Representations (ICLR)*, 2015.

[3] J. Long, E. Shelhamer, and T. Darrell, "Fully Convolutional Networks for Semantic Segmentation," in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2015, pp. 3431–3440.

[4] O. Ronneberger, P. Fischer, and T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation," in *Medical Image Computing and Computer-Assisted Intervention (MICCAI)*, 2015, pp. 234–241.

[5] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, and I. Polosukhin, "Attention Is All You Need," in *Advances in Neural Information Processing Systems*, vol. 30, 2017.

[6] A. Dosovitskiy, L. Beyer, A. Kolesnikov, D. Weissenborn, X. Zhai, T. Unterthiner, M. Dehghani, M. Minderer, G. Heigold, S. Gelly, J. Uszkoreit, and N. Houlsby, "An Image Is Worth 16x16 Words: Transformers for Image Recognition at Scale," in *International Conference on Learning Representations (ICLR)*, 2021.

[7] E. Xie, W. Wang, Z. Yu, A. Anandkumar, J. M. Alvarez, and P. Luo, "SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers," in *Advances in Neural Information Processing Systems*, vol. 34, 2021.

[8] J. Wang, K. Sun, T. Cheng, B. Jiang, C. Deng, Y. Zhao, D. Liu, Y. Mu, M. Tan, X. Wang, W. Liu, and B. Xiao, "Deep High-Resolution Representation Learning for Visual Recognition," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 43, no. 10, pp. 3349–3364, 2021.

[9] Y. Yuan, X. Chen, and J. Wang, "Object-Contextual Representations for Semantic Segmentation," in *Proceedings of the European Conference on Computer Vision (ECCV)*, 2020, pp. 173–190.

[10] P. Bergmann, M. Fauser, D. Sattlegger, and C. Steger, "MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection," in *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2019, pp. 9592–9600.

[11] L.-C. Chen, G. Papandreou, I. Kokkinos, K. Murphy, and A. L. Yuille, "DeepLab: Semantic Image Segmentation with Deep Convolutional Nets, Atrous Convolution, and Fully Connected CRFs," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 40, no. 4, pp. 834–848, 2018.

[12] Z. Liu, Y. Lin, Y. Cao, H. Hu, Y. Wei, Z. Zhang, S. Lin, and B. Guo, "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows," in *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 2021, pp. 10012–10022.

[13] W. Wang, E. Xie, X. Li, D.-P. Fan, K. Song, D. Liang, T. Lu, P. Luo, and L. Shao, "Pyramid Vision Transformer: A Versatile Backbone for Dense Prediction without Convolutions," in *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 2021, pp. 568–578.

[14] D. Gong, L. Liu, V. Le, B. Saha, M. R. Mansour, S. Venkatesh, and A. van den Hengel, "Memorizing Normality to Detect Anomaly: Memory-Augmented Deep Autoencoder for Unsupervised Anomaly Detection," in *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 2019, pp. 1705–1714.

[15] K. Roth, L. Pemula, J. Zepeda, B. Schölkopf, T. Brox, and P. Gehler, "Towards Total Recall in Industrial Anomaly Detection," in *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2022, pp. 14318–14328.

[16] C. Bergmann, M. Fauser, D. Sattlegger, and C. Steger, "Uninformed Students: Student-Teacher Anomaly Detection with Discriminative Latent Embeddings," in *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2020, pp. 4183–4192.

[17] V. Zavrtanik, M. Kristan, and D. Skočaj, "DRAEM — A Discriminatively Trained Reconstruction Embedding for Surface Anomaly Detection," in *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 2021, pp. 8330–8339.

[18] N. Cohen and Y. Hoshen, "Sub-Image Anomaly Detection with Deep Pyramid Correspondences," *arXiv preprint arXiv:2005.02357*, 2020.

[19] T. Defard, A. Setkov, A. Loesch, and R. Audigier, "PaDiM: A Patch Distribution Modeling Framework for Anomaly Detection and Localization," in *International Conference on Pattern Recognition (ICPR)*, 2021.

[20] J. Jeong, Y. Zou, T. Kim, D. Zhang, A. Ravichandran, and O. Dabeer, "WinCLIP: Zero-/Few-Shot Anomaly Classification and Segmentation," in *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2023.

[21] S. Zheng, J. Lu, H. Zhao, X. Zhu, Z. Luo, Y. Wang, Y. Fu, J. Feng, T. Xiang, P. H. Torr, and L. Zhang, "Rethinking Semantic Segmentation from a Sequence-to-Sequence Perspective with Transformers," in *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2021, pp. 6881–6890.

[22] B. Cheng, A. Schwing, and A. Kirillov, "Per-Pixel Classification is Not All You Need for Semantic Segmentation," in *Advances in Neural Information Processing Systems*, vol. 34, 2021.

[23] T.-Y. Lin, P. Dollár, R. Girshick, K. He, B. Hariharan, and S. Belongie, "Feature Pyramid Networks for Object Detection," in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2017, pp. 2117–2125.

[24] I. Loshchilov and F. Hutter, "Decoupled Weight Decay Regularization," in *International Conference on Learning Representations (ICLR)*, 2019.

[25] P. Bergmann, K. Batzner, M. Fauser, D. Sattlegger, and C. Steger, "The MVTec Anomaly Detection Dataset: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection," *International Journal of Computer Vision*, vol. 129, no. 4, pp. 1038–1059, 2021.

[26] A. Howard, R. Sandler, G. Chu, L.-C. Chen, B. Chen, M. Tan, W. Wang, Y. Zhu, R. Pang, V. Vasudevan, Q. V. Le, and H. Adam, "Searching for MobileNetV3," in *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 2019, pp. 1314–1324.

[27] S. Ramirez, "FastAPI," *GitHub*, 2018–present. [Online]. Available: https://github.com/tiangolo/fastapi

---

## Citation Index (for cross-reference)

| # | Short key | Used in |
|---|---|---|
| [1] | Krizhevsky2012 | Ch1, Ch2 |
| [2] | Simonyan2015 | Ch2 |
| [3] | Long2015-FCN | Ch1, Ch2 |
| [4] | Ronneberger2015-UNet | Ch1, Ch2 |
| [5] | Vaswani2017 | Ch1, Ch2 |
| [6] | Dosovitskiy2021-ViT | Ch1, Ch2 |
| [7] | Xie2021-SegFormer | Ch1, Ch2, Ch3 |
| [8] | Wang2021-HRNet | Ch1, Ch2, Ch3 |
| [9] | Yuan2020-OCR | Ch1, Ch3, Ch4 |
| [10] | Bergmann2019-MVTec | Ch1, Ch2, Ch4 |
| [11] | Chen2018-DeepLab | Ch2 |
| [12] | Liu2021-Swin | Ch2 |
| [13] | Wang2021-PVT | Ch2 |
| [14] | Gong2019 | Ch2 |
| [15] | Roth2022-PatchCore | Ch2 |
| [16] | Bergmann2020-StudentTeacher | Ch2 |
| [17] | Zavrtanik2021-DRAEM | Ch2 |
| [18] | Cohen2020-SPADE | Ch2 |
| [19] | Defard2021-PaDiM | Ch2 |
| [20] | Jeong2023-WinCLIP | Ch2, Ch8 |
| [21] | Zheng2021-SETR | Ch2 |
| [22] | Cheng2021-Mask2Former | Ch2 |
| [23] | Lin2017-FPN | Ch3 |
| [24] | Loshchilov2019-AdamW | Ch4 |
| [25] | Bergmann2021-MVTecIJCV | Ch4 |
| [26] | Howard2019-MobileNetV3 | Ch6 |
| [27] | FastAPI | Ch7 |
