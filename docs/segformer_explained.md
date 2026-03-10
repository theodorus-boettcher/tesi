# SegFormer: How It Works

A practical explanation for someone who knows neural networks but not transformers.

---

## 1. The Problem with CNNs for Segmentation

A CNN like HRNet uses convolutions — small sliding windows (e.g., 3x3) that look at local neighborhoods. To understand the full image, CNNs stack many layers so that deeper neurons have a larger "receptive field." But this is indirect: a pixel in a deep layer "sees" a large area only because information has been passed through many intermediate layers, like a game of telephone.

**Example:** In a 512x512 defect image, a scratch might span 200 pixels. A 3x3 convolution only sees 3 pixels at a time. You need ~30+ layers before any single neuron can "see" the full scratch. And even then, the information has been compressed and distorted through all those layers.

**The question:** What if every pixel could directly look at every other pixel in one step?

---

## 2. Background: Convolutions and Filters

Before explaining transformers, let's make sure convolutions are clear, since SegFormer uses them too.

### What is a filter?

A filter is a small grid of learned numbers — a tiny pattern detector. For example, a 3x3 filter on a grayscale image:

```
Filter (vertical edge detector):
[ -1   0   1 ]
[ -1   0   1 ]
[ -1   0   1 ]
```

This is just 9 numbers. The network doesn't hardcode them — it learns them during training via backpropagation. But these specific values happen to detect vertical edges.

### What is a convolution?

Slide the filter across the image. At each position, multiply the filter values with the overlapping pixel values, then sum everything into one number:

```
Image patch (3x3 area around one pixel):

[ 100  100  200 ]
[ 100  100  200 ]
[ 100  100  200 ]

Multiply element-wise with the filter, then sum:

  100*(-1) + 100*0 + 200*1  =  100
  100*(-1) + 100*0 + 200*1  =  100
  100*(-1) + 100*0 + 200*1  =  100
                              -----
                        Sum  =  300   <- one output number
```

The filter found a vertical edge here (left=100 dark, right=200 bright), so the output is high (300). On a uniform patch, the output would be 0.

Slide this across the whole image and you get a new 2D map — bright where the pattern was found, dark where it wasn't.

### Multiple filters = multiple feature maps

One filter detects vertical edges. Another detects horizontal edges. Another detects bright spots. Use 64 filters and you get 64 output maps:

```
Image (512 x 512, 3 channels RGB)
   |
   |--- Filter 1  (7x7x3 = 147 learned numbers) ---> Map 1 (128x128)  "vertical edges"
   |--- Filter 2  (7x7x3 = 147 learned numbers) ---> Map 2 (128x128)  "horizontal edges"
   |--- Filter 3  (7x7x3 = 147 learned numbers) ---> Map 3 (128x128)  "dark spots"
   |    ...
   |--- Filter 64 (7x7x3 = 147 learned numbers) ---> Map 64 (128x128) "some pattern"
```

The output is 128x128 (not 512x512) because stride=4 means the filter jumps 4 pixels at a time.

Stack all 64 maps together: a **128 x 128 x 64** tensor.

### Two ways to look at the same data

This is the key insight that connects CNNs to transformers:

```
CNN perspective:    64 feature maps, each 128x128
                    "64 different pattern images"

Transformer perspective:  128x128 = 16,384 spatial positions, each with 64 numbers
                          "16,384 vectors, each describing one location"
```

Same data, just reshaped. From the transformer's point of view, each spatial position is a **vector**:

```
Position (0,0):  [edge_response=0.8, spot_response=-0.3, ..., pattern64=0.1]
                  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
                  64 numbers that describe "what's happening at this location"
```

**These vectors are what the transformer operates on.** Everything that follows — Q, K, V, attention — works on these vectors.

---

## 3. Self-Attention: The Core Idea

Self-attention is the mechanism that makes transformers work. The idea is simple:

**For each position, ask: "Which other positions in the image should I pay attention to?"**

### How it works, step by step

We'll use a tiny 4x4 image (16 positions). After the convolution, each position has a 64-number vector.

### Step 1: Create Q, K, V

For each vector, we create three new vectors by multiplying with three learned weight matrices. It's the same operation as a dense/linear layer — just matrix multiplication, no activation function:

```
position_vector: [64 numbers]    (from the convolution output)

Q = position_vector x W_q       (W_q is a learned 64x64 matrix)
K = position_vector x W_k       (W_k is a learned 64x64 matrix)
V = position_vector x W_v       (W_v is a learned 64x64 matrix)
```

Each result is also a 64-number vector. We do this for all 16 positions:

```
Position features [16, 64] ---> Q [16, 64]  (via W_q)
                            ---> K [16, 64]  (via W_k)
                            ---> V [16, 64]  (via W_v)
```

The three matrices W_q, W_k, W_v are randomly initialized and learned during training through backpropagation, just like convolution filters. The network learns to make:

- **Q (Query):** "What am I looking for?" — encodes what information this position needs
- **K (Key):** "What do I contain?" — encodes what information this position offers
- **V (Value):** "What is my actual content?" — the information that will be shared

Think of it like a search engine:
- Query = your search terms
- Key = the title/tags of each webpage
- Value = the actual content of the webpage

**Why three separate matrices?** If Q and K used the same transformation, every position would attend most strongly to itself (because dot(x, x) is maximized). Separate matrices let the network learn asymmetric relationships: "position A looks for position B, but position B looks for position C."

### Step 2: Compute attention scores

Each position's Query is compared against every other position's Key using a dot product. High dot product = "these two are relevant to each other."

```
Attention scores = Q x K^T  -->  [16, 16] matrix

           Pos 1  Pos 2  Pos 3  ...  Pos 16
Pos 1    [ 0.9    0.1    0.8   ...   0.2  ]
Pos 2    [ 0.1    0.7    0.3   ...   0.6  ]
  ...
Pos 16   [ 0.2    0.4    0.1   ...   0.9  ]
```

Row i says: "For position i, how relevant is every other position?"

### Step 3: Normalize with softmax

Apply softmax to each row so the scores sum to 1 (become weights):

```
Pos 1: [0.35, 0.02, 0.30, ..., 0.03]  (sums to 1.0)
```

Now position 1 "pays 35% attention to itself, 2% to position 2, 30% to position 3..."

### Step 4: Weighted sum of Values

Each position's new representation is the weighted sum of all positions' Values.

For position 1:
```
New pos 1 = 0.35 * V_1 + 0.02 * V_2 + 0.30 * V_3 + ... + 0.03 * V_16
```

But we need to do this **for every position**, not just position 1. Let's write it all out:

```
New pos 1  = 0.35 * V_1 + 0.02 * V_2 + 0.30 * V_3 + ... + 0.03 * V_16
New pos 2  = 0.05 * V_1 + 0.40 * V_2 + 0.10 * V_3 + ... + 0.08 * V_16
New pos 3  = 0.28 * V_1 + 0.03 * V_2 + 0.32 * V_3 + ... + 0.01 * V_16
...
New pos 16 = 0.01 * V_1 + 0.15 * V_2 + 0.02 * V_3 + ... + 0.45 * V_16
```

Look at the weights (the numbers in front of each V). Collect them into a grid and you get exactly the **attention matrix** from Step 3:

```
Attention matrix A (16 x 16):

              V_1    V_2    V_3   ...   V_16
Pos 1     [ 0.35   0.02   0.30  ...   0.03 ]
Pos 2     [ 0.05   0.40   0.10  ...   0.08 ]
Pos 3     [ 0.28   0.03   0.32  ...   0.01 ]
  ...
Pos 16    [ 0.01   0.15   0.02  ...   0.45 ]
```

The entire operation is just a matrix multiplication:

```
New features = A   x   V
             [16,16]  [16,64]  =  [16, 64]
```

Each row of A contains the attention weights for one position. Multiplying A by V computes all 16 weighted sums in one shot. The result is 16 new vectors, each still 64 numbers, but now each vector contains information gathered from across the entire image, weighted by relevance.

Note: Q and K are "consumed" — they were only used to build the attention matrix A. Only V's information flows forward to the output.

### Why this is powerful for defect segmentation

Imagine a bottle image where there's a crack. With self-attention:
- Positions on the crack attend to other crack positions (they're similar) — their attention weights are high for each other
- Background positions attend to other background positions
- The model can instantly recognize "these far-apart pixels belong to the same defect" without needing deep stacks of convolutions

### The cost problem

Now you can see where the problem comes from. The attention matrix A has **one row per position and one column per position**. For N positions, it's an N x N matrix.

For our 4x4 example, that's a manageable 16 x 16 = 256 entries. But for a real image:

```
4 x 4 image:     N = 16        -> A is 16 x 16           = 256 entries         (trivial)
32 x 32 image:   N = 1,024     -> A is 1,024 x 1,024     = ~1 million entries  (fine)
128 x 128 image: N = 16,384    -> A is 16,384 x 16,384   = ~268 million        (heavy)
512 x 512 image: N = 262,144   -> A is 262,144 x 262,144 = ~68 billion         (impossible)
```

The cost grows **quadratically** with the number of positions. Double the image resolution and the attention matrix becomes 4x larger. A 512x512 image is completely infeasible.

**This is why SegFormer doesn't apply attention at full resolution.** Instead, it works at reduced resolutions (128x128 and smaller) and further shrinks the Key/Value matrices with spatial reduction (explained in section 5.2).

---

## 4. What Happens After Attention: The Transformer Block

The attention step (A x V) gives us 16,384 new vectors where each one now contains information from across the image. But this is just one step inside a **Transformer Block**. A full block has more components:

```
Input vectors (16,384 vectors, each 64 numbers)
     |
     +-----------------------------+
     |                             |  (skip connection: save the input)
  Layer Norm                       |
     |                             |
  Self-Attention (Q,K,V -> A x V) |
     |                             |
  + <------------------------------+  (add the saved input back)
     |
     +-----------------------------+
     |                             |  (another skip connection)
  Layer Norm                       |
     |                             |
  Feed-Forward Network (FFN)       |
     |                             |
  + <------------------------------+  (add again)
     |
Output vectors (16,384 vectors, still 64 numbers each)
```

### Layer Norm

Normalizes each vector to have mean=0 and standard deviation=1. Keeps numbers from exploding or vanishing as the network gets deep. Same idea as batch normalization in CNNs, but applied per-vector instead of per-batch.

### Skip connection (residual)

The `+` adds the block's input back to its output. This is the same idea as ResNet. If the attention layer doesn't learn anything useful, the information still passes through unchanged. This makes deep networks much easier to train.

### Feed-Forward Network (FFN)

Two linear layers with an activation in between. It processes each vector **independently** (no interaction between positions — that was attention's job). Think of it as each position getting "time to think" about the information it just gathered:

```
Standard FFN:
  64 numbers -> Linear(64, 256) -> GELU activation -> Linear(256, 64) -> 64 numbers

Expands to 256 dimensions (more room to compute),
applies a non-linearity, then compresses back to 64.
```

### Stacking blocks

The output of a Transformer Block has the same shape as the input (16,384 vectors of 64 numbers), so you can stack multiple blocks. Each block refines the vectors further:

```
Block 1: attention + FFN  (vectors learn basic relationships)
Block 2: attention + FFN  (builds on what block 1 learned)
Block 3: attention + FFN  (even deeper understanding)
```

After block 1, a vector might know "there's an edge near me." After block 3, it might know "I'm part of a long scratch that runs from top-left to center."

---

## 5. Standard Transformer vs SegFormer

### Standard Vision Transformer (ViT)

A standard Vision Transformer works like this:

```
Image 512x512
     |
  Split into 16x16 non-overlapping patches -> 1,024 vectors of 768 numbers
     |
  Transformer Block x 12   (all at the same resolution, same vector size)
     |
  Average all vectors into one -> 768 numbers
     |
  Linear layer -> class prediction ("cat", "dog", etc.)
```

One resolution, many blocks, classification output. **Not suitable for segmentation** because it loses all spatial detail — you can't predict per-pixel masks from a single averaged vector.

### SegFormer: three key changes

SegFormer modifies this design to make it work for segmentation:

**Change 1: Multiple stages at decreasing resolution** (like a CNN going deeper):

```
Stage 1:  128x128 grid,   64-dim vectors,  3 Transformer Blocks
     |
  Conv(stride=2) to shrink
     |
Stage 2:   64x64  grid,  128-dim vectors,  4 Transformer Blocks
     |
  Conv(stride=2) to shrink
     |
Stage 3:   32x32  grid,  320-dim vectors,  6 Transformer Blocks
     |
  Conv(stride=2) to shrink
     |
Stage 4:   16x16  grid,  512-dim vectors,  3 Transformer Blocks
```

Each stage shrinks the spatial size but increases the vector dimension. Early stages capture fine details (edges, small scratches). Later stages capture global context (full object shape, large defects).

**Change 2: Mix-FFN instead of standard FFN**

```
Standard FFN:    Linear -> GELU -> Linear
SegFormer FFN:   Linear -> 3x3 DepthWise Conv -> GELU -> Linear
                            ^^^^^^^^^^^^^^^^^^
                            this is the difference
```

The 3x3 convolution looks at each vector and its spatial neighbors. This gives the network positional information ("where am I in the image?") without needing explicit position encodings that standard transformers require. The convolution kernel inherently knows about spatial relationships.

**Change 3: MLP decoder for per-pixel output** (instead of averaging into one vector)

The decoder keeps the spatial structure and combines all four stages into per-pixel predictions. Explained in detail in section 6.

### 5.1 Overlapping Patch Embedding (entering each stage)

Before each stage, the image (or feature map) is split into patches using a convolution. Unlike ViT which uses non-overlapping 16x16 patches (creating hard boundaries where the model can't see across edges), SegFormer uses **overlapping** patches:

```
Stage 1: Conv2d(3, 64, kernel=7, stride=4, padding=3)
  Input:  512 x 512 x 3
  Output: 128 x 128 x 64     (4x downsampling)

Stage 2: Conv2d(64, 128, kernel=3, stride=2, padding=1)
  Input:  128 x 128 x 64
  Output: 64 x 64 x 128      (2x downsampling)

Stage 3: Conv2d(128, 320, kernel=3, stride=2, padding=1)
  Input:  64 x 64 x 128
  Output: 32 x 32 x 320      (2x downsampling)

Stage 4: Conv2d(320, 512, kernel=3, stride=2, padding=1)
  Input:  32 x 32 x 320
  Output: 16 x 16 x 512      (2x downsampling)
```

The kernel (7 or 3) is larger than the stride (4 or 2), so patches overlap. This preserves local continuity, which is important for detecting smooth defect boundaries.

### 5.2 Efficient Self-Attention (inside each stage)

Standard self-attention on a 128x128 feature map would need a 16,384 x 16,384 attention matrix (~268 million entries). SegFormer reduces this with **Spatial Reduction Attention (SRA)**.

The idea: keep Q at full resolution (every position still asks its question), but shrink K and V spatially before computing attention. Each position still attends to the whole image, but through a spatially downsampled summary:

```
Stage 1 (128x128 positions, reduction R=8):
  Q: [16384, 64]                         (full resolution queries)
  K: [256, 64]    (128/8=16, 16x16=256)  (reduced keys)
  V: [256, 64]                            (reduced values)

  Attention matrix: [16384, 256]    instead of [16384, 16384]
  That's 64x less computation!

Stage 2 (64x64, R=4):
  Q: [4096, 128]
  K: [256, 128]   (64/4=16, 16x16=256)
  Attention: [4096, 256]

Stage 3 (32x32, R=2):
  Q: [1024, 320]
  K: [256, 320]
  Attention: [1024, 256]

Stage 4 (16x16, R=1 — no reduction needed, already small):
  Q: [256, 512]
  K: [256, 512]
  Attention: [256, 256]
```

The spatial reduction is done with a convolution:
```
K = Conv2d(C, C, kernel=R, stride=R)(features)   # shrinks [H,W] to [H/R, W/R]
V = Conv2d(C, C, kernel=R, stride=R)(features)
```

**In plain terms:** At Stage 1 (high resolution), each position looks at a coarse 16x16 summary of the full image. At Stage 4 (low resolution), each position directly attends to every other position with no reduction.

### 5.3 Multi-Head Attention

Just like CNNs have multiple filters per layer (each detecting a different pattern), transformers use **multiple attention heads**. Each head has its own W_q, W_k, W_v matrices and learns different attention patterns:

```
SegFormer-B2 heads per stage: [1, 2, 5, 8]

Stage 1: 1 head  (each head has 64/1 = 64 dims)
Stage 2: 2 heads (each head has 128/2 = 64 dims)
Stage 3: 5 heads (each head has 320/5 = 64 dims)
Stage 4: 8 heads (each head has 512/8 = 64 dims)
```

Each head computes attention independently on its slice of the vector dimensions. One head might learn to attend to edges, another to texture, another to color. The results are concatenated and projected back:

```
head_1 = Attention(Q_1, K_1, V_1)   # might focus on edges
head_2 = Attention(Q_2, K_2, V_2)   # might focus on texture
...
output = Concat(head_1, head_2, ...) @ W_out
```

### 5.4 Transformer Blocks per Stage

SegFormer-B2 uses this many Transformer Blocks per stage:

```
Stage 1: 3 blocks   (128x128, low-level: edges, scratch boundaries)
Stage 2: 4 blocks   (64x64, mid-level: textures and patterns)
Stage 3: 6 blocks   (32x32, high-level: object parts, defect shapes)
Stage 4: 3 blocks   (16x16, global: full image understanding)
```

Each block = Layer Norm -> Multi-Head Attention -> Layer Norm -> Mix-FFN (with skip connections around each).

---

## 6. The MLP Decoder

After the encoder produces features at 4 scales, the decoder merges them into per-pixel predictions. Unlike heavy decoders (e.g., UNet's skip connections and transposed convolutions), SegFormer uses a **simple MLP**:

```
Stage 1 features: [128x128, 64]  --- Linear(64, 256) ---> [128x128, 256]
Stage 2 features: [64x64, 128]   --- Linear(128, 256) --> [64x64, 256]   -- upsample --> [128x128, 256]
Stage 3 features: [32x32, 320]   --- Linear(320, 256) --> [32x32, 256]   -- upsample --> [128x128, 256]
Stage 4 features: [16x16, 512]   --- Linear(512, 256) --> [16x16, 256]   -- upsample --> [128x128, 256]
```

Then concatenate all four and project to class predictions:

```
Concatenate: [128x128, 256*4] = [128x128, 1024]
    |
Linear(1024, 256)
    |
Linear(256, num_classes)     # num_classes=2 for defect segmentation
    |
Output: [128x128, 2]        # logits for background vs defect
```

**Why so simple?** The encoder already does the heavy lifting. Multi-scale attention at different resolutions means the features are already rich and well-aligned. A simple MLP is enough to combine them.

The output is at **1/4 resolution** (128x128 for a 512x512 input). During evaluation, we bilinearly upsample to the original size and take the argmax to get the final binary mask (0=background, 1=defect).

---

## 7. Full Example: A Bottle Image Through SegFormer-B2

Let's trace a 512x512 bottle image with a crack through the entire network:

```
Input: [1, 3, 512, 512]    (batch=1, RGB, 512x512)

=== ENCODER ===

--- Stage 1: Fine details ---
Patch Embed: Conv(3->64, kernel=7, stride=4)
  -> [1, 64, 128, 128]           16,384 vectors of 64 dims

3 Transformer Blocks (attention R=8, 1 head):
  Each position attends to a 16x16 spatial summary (256 keys)
  -> [1, 64, 128, 128]           captures edges, scratch boundaries

--- Stage 2: Textures ---
Patch Embed: Conv(64->128, kernel=3, stride=2)
  -> [1, 128, 64, 64]            4,096 vectors of 128 dims

4 Transformer Blocks (attention R=4, 2 heads):
  Each position attends to a 16x16 summary (256 keys)
  -> [1, 128, 64, 64]            captures texture patterns

--- Stage 3: Object parts ---
Patch Embed: Conv(128->320, kernel=3, stride=2)
  -> [1, 320, 32, 32]            1,024 vectors of 320 dims

6 Transformer Blocks (attention R=2, 5 heads):
  Each position attends to a 16x16 summary (256 keys)
  -> [1, 320, 32, 32]            captures defect shape, spatial layout

--- Stage 4: Global context ---
Patch Embed: Conv(320->512, kernel=3, stride=2)
  -> [1, 512, 16, 16]            256 vectors of 512 dims

3 Transformer Blocks (attention R=1, 8 heads, no reduction):
  Each position directly attends to all 256 other positions
  -> [1, 512, 16, 16]            full image understanding

=== DECODER ===

Unify all stages to 256 channels + upsample to 128x128:
  F1: [1, 256, 128, 128]         (from Stage 1, already 128x128)
  F2: [1, 256, 128, 128]         (from Stage 2, upsampled 2x)
  F3: [1, 256, 128, 128]         (from Stage 3, upsampled 4x)
  F4: [1, 256, 128, 128]         (from Stage 4, upsampled 8x)

Concatenate: [1, 1024, 128, 128]
Linear(1024, 256): [1, 256, 128, 128]
Linear(256, 2):    [1, 2, 128, 128]     logits for 2 classes

=== OUTPUT ===

Bilinear upsample:  [1, 2, 512, 512]    back to original resolution
Argmax:             [1, 512, 512]        0=background, 1=defect
```

**Total parameters (B2):** ~27.5M (vs ~70.5M for HRNet-W48+OCR)

---

## 8. SegFormer vs CNN (HRNet): Key Differences

| Aspect | CNN (HRNet) | Transformer (SegFormer) |
|--------|-------------|------------------------|
| **How it sees** | Local windows (3x3, 5x5) | Every position looks at every other position |
| **Long-range context** | Indirect (many stacked layers) | Direct (self-attention in one step) |
| **Positional info** | Implicit in convolution grids | Implicit via depth-wise convolutions in Mix-FFN |
| **Multi-scale** | Parallel high/low resolution branches | Sequential stages at decreasing resolution |
| **Decoder** | Complex (feature fusion, upsampling) | Simple MLP |
| **Parameters** | ~70.5M (W48) | ~27.5M (B2) |
| **Inductive bias** | Strong (locality, translation equivariance) | Weak (learns patterns from data) |

### Inductive bias — the key conceptual difference

- CNNs **assume** nearby pixels are more important (built into the 3x3 kernel). This is usually true, so CNNs learn quickly with less data.
- Transformers **make no assumption** — they learn which pixels matter from the data. This is more flexible but needs more data to learn what CNNs get "for free."

For defect segmentation on MVTec AD (relatively small dataset), the CNN's inductive bias could be an advantage. But SegFormer compensates with pretrained weights from large datasets (ImageNet/ADE20K), so it starts with good features already learned.

---

## 9. Summary

```
SegFormer = Hierarchical Transformer Encoder + Lightweight MLP Decoder

Encoder (4 stages):
  For each stage:
    1. Patch Embedding (Conv) - shrinks spatial resolution, increases vector dims
    2. N Transformer Blocks, each:
       a. Layer Norm
       b. Efficient Multi-Head Self-Attention (with spatial reduction on K,V)
       c. Skip connection (add)
       d. Layer Norm
       e. Mix-FFN (Linear -> 3x3 DW-Conv -> GELU -> Linear)
       f. Skip connection (add)

  Stage 1: 128x128,  64-dim,  R=8, 1 head,  3 blocks  (fine details)
  Stage 2:  64x64,  128-dim,  R=4, 2 heads, 4 blocks  (textures)
  Stage 3:  32x32,  320-dim,  R=2, 5 heads, 6 blocks  (object parts)
  Stage 4:  16x16,  512-dim,  R=1, 8 heads, 3 blocks  (global)

Decoder:
  All 4 stage outputs -> Linear to 256 dims -> Upsample to 128x128
  Concatenate [1024] -> Linear(256) -> Linear(num_classes)

Output: [128x128, 2] -> upsample to original size -> argmax -> binary mask
```
