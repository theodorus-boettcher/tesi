"""
OCR (Object-Contextual Representations) Module for Semantic Segmentation.

Ported from the official HRNet-Semantic-Segmentation repository:
https://github.com/HRNet/HRNet-Semantic-Segmentation

This module implements the OCR approach which augments the representation of each pixel
by aggregating representations of object regions, thus capturing object context for
improved semantic segmentation.

Reference:
    Yuan, Y., Chen, X., & Wang, J. (2020). Object-Contextual Representations for
    Semantic Segmentation. ECCV 2020.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BNReLU(nn.Sequential):
    """Batch Normalization followed by ReLU activation."""

    def __init__(self, num_features: int, **kwargs):
        super(BNReLU, self).__init__(
            nn.BatchNorm2d(num_features, **kwargs),
            nn.ReLU(inplace=True)
        )


class SpatialGatherModule(nn.Module):
    """
    Spatial Gather Module for aggregating context features.

    This module aggregates context features according to the initial
    probability distribution. It employs a soft-weighted method to
    aggregate the context, producing object region representations.

    The module computes:
        ocr_context = softmax(scale * probs) @ feats

    Args:
        num_classes: Number of classes (used for probability channels).
        scale: Scaling factor for softmax temperature. Default: 1.

    Input:
        feats: Feature maps of shape (N, C, H, W)
        probs: Probability maps of shape (N, num_classes, H, W)

    Output:
        Object region representations of shape (N, C, num_classes, 1)
    """

    def __init__(self, num_classes: int = 0, scale: int = 1):
        super(SpatialGatherModule, self).__init__()
        self.num_classes = num_classes
        self.scale = scale

    def forward(self, feats: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
        batch_size, c, h, w = probs.size()

        # Reshape probability maps: (N, C, H, W) -> (N, C, H*W)
        probs = probs.view(batch_size, c, -1)

        # Reshape feature maps: (N, F, H, W) -> (N, H*W, F)
        feats = feats.view(batch_size, feats.size(1), -1)
        feats = feats.permute(0, 2, 1)

        # Apply softmax with temperature scaling
        probs = F.softmax(self.scale * probs, dim=2)

        # Aggregate context: (N, C, H*W) @ (N, H*W, F) -> (N, C, F) -> (N, F, C, 1)
        ocr_context = torch.matmul(probs, feats)
        ocr_context = ocr_context.permute(0, 2, 1).unsqueeze(3)

        return ocr_context


class ObjectAttentionBlock(nn.Module):
    """
    Object Attention Block for computing pixel-object attention.

    This block computes attention between pixel features and object region
    representations (proxy features). It uses scaled dot-product attention
    to aggregate object context for each pixel.

    The attention mechanism:
        1. Project pixels to queries via f_pixel
        2. Project objects to keys via f_object
        3. Project objects to values via f_down
        4. Compute attention: softmax(Q @ K^T / sqrt(d)) @ V
        5. Project back to input dimension via f_up

    Args:
        in_channels: Number of input feature channels.
        key_channels: Number of channels for key/query projections.
        scale: Spatial scale factor for pooling (memory efficiency). Default: 1.
    """

    def __init__(
        self,
        in_channels: int,
        key_channels: int,
        scale: int = 1
    ):
        super(ObjectAttentionBlock, self).__init__()
        self.scale = scale
        self.in_channels = in_channels
        self.key_channels = key_channels

        # Optional pooling for memory efficiency
        self.pool = nn.MaxPool2d(kernel_size=(scale, scale))

        # Query projection: pixel features -> query
        self.f_pixel = nn.Sequential(
            nn.Conv2d(
                in_channels=self.in_channels,
                out_channels=self.key_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=False
            ),
            BNReLU(self.key_channels),
            nn.Conv2d(
                in_channels=self.key_channels,
                out_channels=self.key_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=False
            ),
            BNReLU(self.key_channels),
        )

        # Key projection: object features -> key
        self.f_object = nn.Sequential(
            nn.Conv2d(
                in_channels=self.in_channels,
                out_channels=self.key_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=False
            ),
            BNReLU(self.key_channels),
            nn.Conv2d(
                in_channels=self.key_channels,
                out_channels=self.key_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=False
            ),
            BNReLU(self.key_channels),
        )

        # Value projection: object features -> value
        self.f_down = nn.Sequential(
            nn.Conv2d(
                in_channels=self.in_channels,
                out_channels=self.key_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=False
            ),
            BNReLU(self.key_channels),
        )

        # Output projection: attention output -> original dimension
        self.f_up = nn.Sequential(
            nn.Conv2d(
                in_channels=self.key_channels,
                out_channels=self.in_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=False
            ),
            BNReLU(self.in_channels),
        )

    def forward(self, x: torch.Tensor, proxy: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of Object Attention Block.

        Args:
            x: Pixel features of shape (N, C, H, W)
            proxy: Object region representations of shape (N, C, num_classes, 1)

        Returns:
            Context-augmented features of shape (N, C, H, W)
        """
        batch_size, h, w = x.size(0), x.size(2), x.size(3)

        # Optional spatial pooling for memory efficiency
        if self.scale > 1:
            x = self.pool(x)

        # Compute query from pixel features: (N, key_channels, H*W) -> (N, H*W, key_channels)
        query = self.f_pixel(x).view(batch_size, self.key_channels, -1)
        query = query.permute(0, 2, 1)

        # Compute key from object features: (N, key_channels, num_classes)
        key = self.f_object(proxy).view(batch_size, self.key_channels, -1)

        # Compute value from object features: (N, key_channels, num_classes) -> (N, num_classes, key_channels)
        value = self.f_down(proxy).view(batch_size, self.key_channels, -1)
        value = value.permute(0, 2, 1)

        # Scaled dot-product attention
        # sim_map: (N, H*W, num_classes)
        sim_map = torch.matmul(query, key)
        sim_map = (self.key_channels ** -0.5) * sim_map
        sim_map = F.softmax(sim_map, dim=-1)

        # Aggregate context: (N, H*W, num_classes) @ (N, num_classes, key_channels) -> (N, H*W, key_channels)
        context = torch.matmul(sim_map, value)
        context = context.permute(0, 2, 1).contiguous()
        context = context.view(batch_size, self.key_channels, *x.size()[2:])

        # Project back to input dimension
        context = self.f_up(context)

        # Upsample if pooling was applied
        if self.scale > 1:
            context = F.interpolate(
                input=context,
                size=(h, w),
                mode='bilinear',
                align_corners=True
            )

        return context


class SpatialOCRModule(nn.Module):
    """
    Spatial OCR Module for context aggregation and feature fusion.

    This module combines the object attention mechanism with feature fusion.
    It applies object-contextual attention to pixel features, then concatenates
    the context with original features and refines via convolution.

    Architecture:
        1. Object Attention Block: computes context from pixel-object attention
        2. Concatenation: [context, original_features]
        3. Conv-BN-Dropout: refine fused features

    Args:
        in_channels: Number of input feature channels.
        key_channels: Number of channels for attention key/query projections.
        out_channels: Number of output channels.
        scale: Spatial scale factor for attention block. Default: 1.
        dropout: Dropout probability. Default: 0.1.
    """

    def __init__(
        self,
        in_channels: int,
        key_channels: int,
        out_channels: int,
        scale: int = 1,
        dropout: float = 0.1
    ):
        super(SpatialOCRModule, self).__init__()

        # Object-contextual attention block
        self.object_context_block = ObjectAttentionBlock(
            in_channels=in_channels,
            key_channels=key_channels,
            scale=scale
        )

        # Feature fusion: concatenate context and original features
        _in_channels = 2 * in_channels

        # Refinement: conv-bn-dropout
        self.conv_bn_dropout = nn.Sequential(
            nn.Conv2d(
                _in_channels,
                out_channels,
                kernel_size=1,
                padding=0,
                bias=False
            ),
            BNReLU(out_channels),
            nn.Dropout2d(dropout)
        )

    def forward(self, feats: torch.Tensor, proxy_feats: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of Spatial OCR Module.

        Args:
            feats: Pixel features of shape (N, C, H, W)
            proxy_feats: Object region representations of shape (N, C, num_classes, 1)

        Returns:
            Context-augmented features of shape (N, out_channels, H, W)
        """
        # Compute object context via attention
        context = self.object_context_block(feats, proxy_feats)

        # Concatenate and refine
        output = self.conv_bn_dropout(torch.cat([context, feats], dim=1))

        return output


class OCRHead(nn.Module):
    """
    OCR Head for Semantic Segmentation.

    This head takes multi-scale features from an HRNet backbone and applies
    the OCR module for context-aware semantic segmentation.

    Architecture:
        1. Feature projection: project input features to mid_channels
        2. Auxiliary head: initial coarse segmentation for soft region generation
        3. Spatial Gather: aggregate object region representations
        4. Spatial OCR: apply object-contextual attention and fusion
        5. Final head: produce final segmentation logits

    Args:
        in_channels: Number of input channels from backbone
                     (e.g., 720 for HRNet-W48: 48+96+192+384).
        mid_channels: Number of intermediate feature channels. Default: 512.
        key_channels: Number of channels for attention projections. Default: 256.
        num_classes: Number of output segmentation classes. Default: 2.
        dropout: Dropout probability for OCR module. Default: 0.1.

    Input:
        x: Aggregated multi-scale features of shape (N, in_channels, H, W)

    Output:
        out: Final segmentation logits of shape (N, num_classes, H, W)
        aux_out: Auxiliary segmentation logits of shape (N, num_classes, H, W)
    """

    def __init__(
        self,
        in_channels: int,
        mid_channels: int = 512,
        key_channels: int = 256,
        num_classes: int = 2,
        dropout: float = 0.1
    ):
        super(OCRHead, self).__init__()

        self.in_channels = in_channels
        self.mid_channels = mid_channels
        self.key_channels = key_channels
        self.num_classes = num_classes

        # Feature projection: reduce backbone features to mid_channels
        self.conv3x3_ocr = nn.Sequential(
            nn.Conv2d(
                in_channels,
                mid_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),
            BNReLU(mid_channels),
        )

        # Auxiliary head: coarse segmentation for soft region generation
        self.aux_head = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=False
            ),
            BNReLU(in_channels),
            nn.Conv2d(
                in_channels,
                num_classes,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=True
            )
        )

        # Spatial Gather: aggregate object region representations
        self.ocr_gather_head = SpatialGatherModule(num_classes=num_classes)

        # Spatial OCR: object-contextual attention and fusion
        self.ocr_distri_head = SpatialOCRModule(
            in_channels=mid_channels,
            key_channels=key_channels,
            out_channels=mid_channels,
            scale=1,
            dropout=dropout
        )

        # Final classification head
        self.cls_head = nn.Conv2d(
            mid_channels,
            num_classes,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True
        )

    def forward(self, x: torch.Tensor) -> tuple:
        """
        Forward pass of OCR Head.

        Args:
            x: Aggregated multi-scale features of shape (N, in_channels, H, W)

        Returns:
            Tuple of:
                - out: Final segmentation logits of shape (N, num_classes, H, W)
                - aux_out: Auxiliary segmentation logits of shape (N, num_classes, H, W)
        """
        # Project features to mid_channels
        feats = self.conv3x3_ocr(x)

        # Compute auxiliary (coarse) segmentation
        aux_out = self.aux_head(x)

        # Aggregate object region representations using coarse segmentation
        context = self.ocr_gather_head(feats, aux_out)

        # Apply object-contextual attention
        feats = self.ocr_distri_head(feats, context)

        # Final classification
        out = self.cls_head(feats)

        return out, aux_out


def build_ocr_head(
    in_channels: int,
    mid_channels: int = 512,
    key_channels: int = 256,
    num_classes: int = 2,
    dropout: float = 0.1
) -> OCRHead:
    """
    Build an OCR head for semantic segmentation.

    Args:
        in_channels: Number of input channels from backbone.
        mid_channels: Number of intermediate feature channels. Default: 512.
        key_channels: Number of channels for attention projections. Default: 256.
        num_classes: Number of output segmentation classes. Default: 2.
        dropout: Dropout probability. Default: 0.1.

    Returns:
        OCRHead module.

    Example:
        >>> # For HRNet-W48 backbone (48+96+192+384=720 channels)
        >>> ocr_head = build_ocr_head(
        ...     in_channels=720,
        ...     mid_channels=512,
        ...     key_channels=256,
        ...     num_classes=19  # Cityscapes
        ... )
        >>> # For HRNet-W32 backbone (32+64+128+256=480 channels)
        >>> ocr_head = build_ocr_head(
        ...     in_channels=480,
        ...     mid_channels=512,
        ...     key_channels=256,
        ...     num_classes=2  # Binary segmentation
        ... )
    """
    return OCRHead(
        in_channels=in_channels,
        mid_channels=mid_channels,
        key_channels=key_channels,
        num_classes=num_classes,
        dropout=dropout
    )


if __name__ == "__main__":
    # Test the OCR modules
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Test configuration for HRNet-W48
    batch_size = 2
    in_channels = 720  # 48 + 96 + 192 + 384
    mid_channels = 512
    key_channels = 256
    num_classes = 2
    height, width = 128, 128

    # Create dummy input
    x = torch.randn(batch_size, in_channels, height, width).to(device)

    # Build OCR head
    ocr_head = build_ocr_head(
        in_channels=in_channels,
        mid_channels=mid_channels,
        key_channels=key_channels,
        num_classes=num_classes
    ).to(device)

    # Forward pass
    out, aux_out = ocr_head(x)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Auxiliary output shape: {aux_out.shape}")
    print(f"Number of parameters: {sum(p.numel() for p in ocr_head.parameters()):,}")

    # Test individual modules
    print("\n--- Testing individual modules ---")

    # SpatialGatherModule
    gather = SpatialGatherModule(num_classes=num_classes).to(device)
    feats = torch.randn(batch_size, mid_channels, height, width).to(device)
    probs = torch.randn(batch_size, num_classes, height, width).to(device)
    context = gather(feats, probs)
    print(f"SpatialGatherModule output: {context.shape}")

    # ObjectAttentionBlock
    attn = ObjectAttentionBlock(
        in_channels=mid_channels,
        key_channels=key_channels
    ).to(device)
    attn_out = attn(feats, context)
    print(f"ObjectAttentionBlock output: {attn_out.shape}")

    # SpatialOCRModule
    ocr = SpatialOCRModule(
        in_channels=mid_channels,
        key_channels=key_channels,
        out_channels=mid_channels
    ).to(device)
    ocr_out = ocr(feats, context)
    print(f"SpatialOCRModule output: {ocr_out.shape}")
