"""
HRNet Backbone for Semantic Segmentation.

Ported from the official HRNet-Semantic-Segmentation repository:
https://github.com/HRNet/HRNet-Semantic-Segmentation

HRNet maintains high-resolution representations through the whole process
by connecting high-to-low resolution convolutions in parallel and repeatedly
performing multi-scale fusions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Optional, Tuple


# Batch normalization momentum and epsilon
BN_MOMENTUM = 0.1


def conv3x3(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    """3x3 convolution with padding."""
    return nn.Conv2d(
        in_planes, out_planes, kernel_size=3, stride=stride,
        padding=1, bias=False
    )


class BasicBlock(nn.Module):
    """Basic residual block for HRNet.

    Used in the high-resolution branches where maintaining spatial
    resolution is important.
    """
    expansion = 1

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None
    ):
        super(BasicBlock, self).__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out = out + residual
        out = self.relu(out)

        return out


class Bottleneck(nn.Module):
    """Bottleneck residual block for HRNet.

    Used in the stem and transition layers where channel expansion
    is needed.
    """
    expansion = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None
    ):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=stride,
            padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.conv3 = nn.Conv2d(
            planes, planes * self.expansion, kernel_size=1, bias=False
        )
        self.bn3 = nn.BatchNorm2d(planes * self.expansion, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out = out + residual
        out = self.relu(out)

        return out


class HighResolutionModule(nn.Module):
    """High-Resolution Module for HRNet.

    This module maintains multiple parallel branches at different resolutions
    and performs multi-scale fusion between them.

    Args:
        num_branches: Number of parallel branches
        blocks: Block type (BasicBlock or Bottleneck)
        num_blocks: Number of blocks per branch
        num_inchannels: Input channels for each branch
        num_channels: Output channels for each branch
        fuse_method: Method for fusing multi-scale features ('SUM')
        multi_scale_output: Whether to output all scales or just the highest resolution
    """

    def __init__(
        self,
        num_branches: int,
        blocks: type,
        num_blocks: List[int],
        num_inchannels: List[int],
        num_channels: List[int],
        fuse_method: str,
        multi_scale_output: bool = True
    ):
        super(HighResolutionModule, self).__init__()
        self._check_branches(
            num_branches, num_blocks, num_inchannels, num_channels
        )

        self.num_inchannels = num_inchannels
        self.fuse_method = fuse_method
        self.num_branches = num_branches

        self.multi_scale_output = multi_scale_output

        self.branches = self._make_branches(
            num_branches, blocks, num_blocks, num_channels
        )
        self.fuse_layers = self._make_fuse_layers()
        self.relu = nn.ReLU(inplace=True)

    def _check_branches(
        self,
        num_branches: int,
        num_blocks: List[int],
        num_inchannels: List[int],
        num_channels: List[int]
    ):
        """Validate branch configuration."""
        if num_branches != len(num_blocks):
            error_msg = f'NUM_BRANCHES({num_branches}) != NUM_BLOCKS({len(num_blocks)})'
            raise ValueError(error_msg)

        if num_branches != len(num_channels):
            error_msg = f'NUM_BRANCHES({num_branches}) != NUM_CHANNELS({len(num_channels)})'
            raise ValueError(error_msg)

        if num_branches != len(num_inchannels):
            error_msg = f'NUM_BRANCHES({num_branches}) != NUM_INCHANNELS({len(num_inchannels)})'
            raise ValueError(error_msg)

    def _make_one_branch(
        self,
        branch_index: int,
        block: type,
        num_blocks: int,
        num_channels: int,
        stride: int = 1
    ) -> nn.Sequential:
        """Create a single branch of the module."""
        downsample = None
        if stride != 1 or \
                self.num_inchannels[branch_index] != num_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(
                    self.num_inchannels[branch_index],
                    num_channels * block.expansion,
                    kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(
                    num_channels * block.expansion, momentum=BN_MOMENTUM
                ),
            )

        layers = []
        layers.append(
            block(
                self.num_inchannels[branch_index],
                num_channels,
                stride,
                downsample
            )
        )
        self.num_inchannels[branch_index] = num_channels * block.expansion
        for _ in range(1, num_blocks):
            layers.append(
                block(self.num_inchannels[branch_index], num_channels)
            )

        return nn.Sequential(*layers)

    def _make_branches(
        self,
        num_branches: int,
        block: type,
        num_blocks: List[int],
        num_channels: List[int]
    ) -> nn.ModuleList:
        """Create all branches of the module."""
        branches = []

        for i in range(num_branches):
            branches.append(
                self._make_one_branch(i, block, num_blocks[i], num_channels[i])
            )

        return nn.ModuleList(branches)

    def _make_fuse_layers(self) -> nn.ModuleList:
        """Create fusion layers for multi-scale feature aggregation.

        For each output resolution, create layers to transform features
        from all input resolutions to match the output resolution.
        """
        if self.num_branches == 1:
            return None

        num_branches = self.num_branches
        num_inchannels = self.num_inchannels
        fuse_layers = []
        for i in range(num_branches if self.multi_scale_output else 1):
            fuse_layer = []
            for j in range(num_branches):
                if j > i:
                    # Upsample: lower resolution to higher resolution
                    fuse_layer.append(
                        nn.Sequential(
                            nn.Conv2d(
                                num_inchannels[j],
                                num_inchannels[i],
                                kernel_size=1,
                                stride=1,
                                padding=0,
                                bias=False
                            ),
                            nn.BatchNorm2d(num_inchannels[i], momentum=BN_MOMENTUM)
                        )
                    )
                elif j == i:
                    # Same resolution: identity
                    fuse_layer.append(None)
                else:
                    # Downsample: higher resolution to lower resolution
                    conv3x3s = []
                    for k in range(i - j):
                        if k == i - j - 1:
                            num_outchannels_conv3x3 = num_inchannels[i]
                            conv3x3s.append(
                                nn.Sequential(
                                    nn.Conv2d(
                                        num_inchannels[j],
                                        num_outchannels_conv3x3,
                                        kernel_size=3,
                                        stride=2,
                                        padding=1,
                                        bias=False
                                    ),
                                    nn.BatchNorm2d(
                                        num_outchannels_conv3x3, momentum=BN_MOMENTUM
                                    )
                                )
                            )
                        else:
                            num_outchannels_conv3x3 = num_inchannels[j]
                            conv3x3s.append(
                                nn.Sequential(
                                    nn.Conv2d(
                                        num_inchannels[j],
                                        num_outchannels_conv3x3,
                                        kernel_size=3,
                                        stride=2,
                                        padding=1,
                                        bias=False
                                    ),
                                    nn.BatchNorm2d(
                                        num_outchannels_conv3x3, momentum=BN_MOMENTUM
                                    ),
                                    nn.ReLU(inplace=True)
                                )
                            )
                    fuse_layer.append(nn.Sequential(*conv3x3s))
            fuse_layers.append(nn.ModuleList(fuse_layer))

        return nn.ModuleList(fuse_layers)

    def get_num_inchannels(self) -> List[int]:
        """Return the number of input channels for each branch."""
        return self.num_inchannels

    def forward(self, x: List[torch.Tensor]) -> List[torch.Tensor]:
        """Forward pass through the module.

        Args:
            x: List of tensors, one for each branch/resolution

        Returns:
            List of fused tensors for each output resolution
        """
        if self.num_branches == 1:
            return [self.branches[0](x[0])]

        # Process each branch
        for i in range(self.num_branches):
            x[i] = self.branches[i](x[i])

        # Fuse multi-scale features
        x_fuse = []
        for i in range(len(self.fuse_layers)):
            y = x[0] if i == 0 else self.fuse_layers[i][0](x[0])
            for j in range(1, self.num_branches):
                if i == j:
                    y = y + x[j]
                elif j > i:
                    # Upsample
                    width_output = x[i].shape[-1]
                    height_output = x[i].shape[-2]
                    y = y + F.interpolate(
                        self.fuse_layers[i][j](x[j]),
                        size=[height_output, width_output],
                        mode='bilinear',
                        align_corners=True
                    )
                else:
                    # Downsample
                    y = y + self.fuse_layers[i][j](x[j])
            x_fuse.append(self.relu(y))

        return x_fuse


blocks_dict = {
    'BASIC': BasicBlock,
    'BOTTLENECK': Bottleneck
}


class HRNet(nn.Module):
    """High-Resolution Network (HRNet) backbone for semantic segmentation.

    HRNet maintains high-resolution representations through the whole process,
    making it particularly suitable for position-sensitive tasks like
    semantic segmentation.

    Architecture:
        1. Stem: Two 3x3 convolutions
        2. Stage 1: High-resolution branch with bottleneck blocks
        3. Stage 2-4: Parallel multi-resolution branches with fusion

    Args:
        config: Configuration dictionary containing network architecture details
    """

    def __init__(self, config: Dict):
        super(HRNet, self).__init__()

        self.config = config

        # Stem network: two 3x3 convolutions
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64, momentum=BN_MOMENTUM)
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(64, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)

        # Stage 1
        self.stage1_cfg = config['STAGE1']
        num_channels = self.stage1_cfg['NUM_CHANNELS'][0]
        block = blocks_dict[self.stage1_cfg['BLOCK']]
        num_blocks = self.stage1_cfg['NUM_BLOCKS'][0]
        self.layer1 = self._make_layer(block, 64, num_channels, num_blocks)
        stage1_out_channel = block.expansion * num_channels

        # Stage 2
        self.stage2_cfg = config['STAGE2']
        num_channels = self.stage2_cfg['NUM_CHANNELS']
        block = blocks_dict[self.stage2_cfg['BLOCK']]
        num_channels = [
            num_channels[i] * block.expansion for i in range(len(num_channels))
        ]
        self.transition1 = self._make_transition_layer(
            [stage1_out_channel], num_channels
        )
        self.stage2, pre_stage_channels = self._make_stage(
            self.stage2_cfg, num_channels
        )

        # Stage 3
        self.stage3_cfg = config['STAGE3']
        num_channels = self.stage3_cfg['NUM_CHANNELS']
        block = blocks_dict[self.stage3_cfg['BLOCK']]
        num_channels = [
            num_channels[i] * block.expansion for i in range(len(num_channels))
        ]
        self.transition2 = self._make_transition_layer(
            pre_stage_channels, num_channels
        )
        self.stage3, pre_stage_channels = self._make_stage(
            self.stage3_cfg, num_channels
        )

        # Stage 4
        self.stage4_cfg = config['STAGE4']
        num_channels = self.stage4_cfg['NUM_CHANNELS']
        block = blocks_dict[self.stage4_cfg['BLOCK']]
        num_channels = [
            num_channels[i] * block.expansion for i in range(len(num_channels))
        ]
        self.transition3 = self._make_transition_layer(
            pre_stage_channels, num_channels
        )
        self.stage4, pre_stage_channels = self._make_stage(
            self.stage4_cfg, num_channels, multi_scale_output=True
        )

        self.stage_out_channels = pre_stage_channels

        # Initialize weights
        self._init_weights()

    def _make_transition_layer(
        self,
        num_channels_pre_layer: List[int],
        num_channels_cur_layer: List[int]
    ) -> nn.ModuleList:
        """Create transition layers between stages.

        Transition layers adjust the number of branches and channels
        when moving from one stage to the next.
        """
        num_branches_cur = len(num_channels_cur_layer)
        num_branches_pre = len(num_channels_pre_layer)

        transition_layers = []
        for i in range(num_branches_cur):
            if i < num_branches_pre:
                if num_channels_cur_layer[i] != num_channels_pre_layer[i]:
                    transition_layers.append(
                        nn.Sequential(
                            nn.Conv2d(
                                num_channels_pre_layer[i],
                                num_channels_cur_layer[i],
                                kernel_size=3,
                                stride=1,
                                padding=1,
                                bias=False
                            ),
                            nn.BatchNorm2d(
                                num_channels_cur_layer[i], momentum=BN_MOMENTUM
                            ),
                            nn.ReLU(inplace=True)
                        )
                    )
                else:
                    transition_layers.append(None)
            else:
                # New branch with lower resolution
                conv3x3s = []
                for j in range(i + 1 - num_branches_pre):
                    inchannels = num_channels_pre_layer[-1]
                    outchannels = (
                        num_channels_cur_layer[i]
                        if j == i - num_branches_pre else inchannels
                    )
                    conv3x3s.append(
                        nn.Sequential(
                            nn.Conv2d(
                                inchannels,
                                outchannels,
                                kernel_size=3,
                                stride=2,
                                padding=1,
                                bias=False
                            ),
                            nn.BatchNorm2d(outchannels, momentum=BN_MOMENTUM),
                            nn.ReLU(inplace=True)
                        )
                    )
                transition_layers.append(nn.Sequential(*conv3x3s))

        return nn.ModuleList(transition_layers)

    def _make_layer(
        self,
        block: type,
        inplanes: int,
        planes: int,
        blocks: int,
        stride: int = 1
    ) -> nn.Sequential:
        """Create a layer of residual blocks."""
        downsample = None
        if stride != 1 or inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(
                    inplanes,
                    planes * block.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),
                nn.BatchNorm2d(planes * block.expansion, momentum=BN_MOMENTUM),
            )

        layers = []
        layers.append(block(inplanes, planes, stride, downsample))
        inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(inplanes, planes))

        return nn.Sequential(*layers)

    def _make_stage(
        self,
        layer_config: Dict,
        num_inchannels: List[int],
        multi_scale_output: bool = True
    ) -> Tuple[nn.Sequential, List[int]]:
        """Create a stage with multiple HighResolutionModules."""
        num_modules = layer_config['NUM_MODULES']
        num_branches = layer_config['NUM_BRANCHES']
        num_blocks = layer_config['NUM_BLOCKS']
        num_channels = layer_config['NUM_CHANNELS']
        block = blocks_dict[layer_config['BLOCK']]
        fuse_method = layer_config['FUSE_METHOD']

        modules = []
        for i in range(num_modules):
            # Only the last module needs multi_scale_output
            if not multi_scale_output and i == num_modules - 1:
                reset_multi_scale_output = False
            else:
                reset_multi_scale_output = True

            modules.append(
                HighResolutionModule(
                    num_branches,
                    block,
                    num_blocks,
                    num_inchannels,
                    num_channels,
                    fuse_method,
                    reset_multi_scale_output
                )
            )
            num_inchannels = modules[-1].get_num_inchannels()

        return nn.Sequential(*modules), num_inchannels

    def _init_weights(self):
        """Initialize weights using Kaiming normal for conv and constant for BN."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode='fan_out', nonlinearity='relu'
                )
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Forward pass through HRNet.

        Args:
            x: Input tensor of shape (N, 3, H, W)

        Returns:
            List of feature maps at different resolutions:
            - x_list[0]: 1/4 resolution, highest
            - x_list[1]: 1/8 resolution
            - x_list[2]: 1/16 resolution
            - x_list[3]: 1/32 resolution, lowest
        """
        # Stem
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)

        # Stage 1
        x = self.layer1(x)

        # Stage 2
        x_list = []
        for i in range(self.stage2_cfg['NUM_BRANCHES']):
            if self.transition1[i] is not None:
                x_list.append(self.transition1[i](x))
            else:
                x_list.append(x)
        y_list = self.stage2(x_list)

        # Stage 3
        x_list = []
        for i in range(self.stage3_cfg['NUM_BRANCHES']):
            if self.transition2[i] is not None:
                if i < self.stage2_cfg['NUM_BRANCHES']:
                    x_list.append(self.transition2[i](y_list[i]))
                else:
                    x_list.append(self.transition2[i](y_list[-1]))
            else:
                x_list.append(y_list[i])
        y_list = self.stage3(x_list)

        # Stage 4
        x_list = []
        for i in range(self.stage4_cfg['NUM_BRANCHES']):
            if self.transition3[i] is not None:
                if i < self.stage3_cfg['NUM_BRANCHES']:
                    x_list.append(self.transition3[i](y_list[i]))
                else:
                    x_list.append(self.transition3[i](y_list[-1]))
            else:
                x_list.append(y_list[i])
        x = self.stage4(x_list)

        return x

    def get_output_channels(self) -> List[int]:
        """Return the number of output channels for each resolution."""
        return self.stage_out_channels


# HRNet configuration for different variants
HRNET_CONFIGS = {
    'w18': {
        'STAGE1': {
            'NUM_MODULES': 1,
            'NUM_BRANCHES': 1,
            'BLOCK': 'BOTTLENECK',
            'NUM_BLOCKS': [4],
            'NUM_CHANNELS': [64],
            'FUSE_METHOD': 'SUM',
        },
        'STAGE2': {
            'NUM_MODULES': 1,
            'NUM_BRANCHES': 2,
            'BLOCK': 'BASIC',
            'NUM_BLOCKS': [4, 4],
            'NUM_CHANNELS': [18, 36],
            'FUSE_METHOD': 'SUM',
        },
        'STAGE3': {
            'NUM_MODULES': 4,
            'NUM_BRANCHES': 3,
            'BLOCK': 'BASIC',
            'NUM_BLOCKS': [4, 4, 4],
            'NUM_CHANNELS': [18, 36, 72],
            'FUSE_METHOD': 'SUM',
        },
        'STAGE4': {
            'NUM_MODULES': 3,
            'NUM_BRANCHES': 4,
            'BLOCK': 'BASIC',
            'NUM_BLOCKS': [4, 4, 4, 4],
            'NUM_CHANNELS': [18, 36, 72, 144],
            'FUSE_METHOD': 'SUM',
        },
    },
    'w32': {
        'STAGE1': {
            'NUM_MODULES': 1,
            'NUM_BRANCHES': 1,
            'BLOCK': 'BOTTLENECK',
            'NUM_BLOCKS': [4],
            'NUM_CHANNELS': [64],
            'FUSE_METHOD': 'SUM',
        },
        'STAGE2': {
            'NUM_MODULES': 1,
            'NUM_BRANCHES': 2,
            'BLOCK': 'BASIC',
            'NUM_BLOCKS': [4, 4],
            'NUM_CHANNELS': [32, 64],
            'FUSE_METHOD': 'SUM',
        },
        'STAGE3': {
            'NUM_MODULES': 4,
            'NUM_BRANCHES': 3,
            'BLOCK': 'BASIC',
            'NUM_BLOCKS': [4, 4, 4],
            'NUM_CHANNELS': [32, 64, 128],
            'FUSE_METHOD': 'SUM',
        },
        'STAGE4': {
            'NUM_MODULES': 3,
            'NUM_BRANCHES': 4,
            'BLOCK': 'BASIC',
            'NUM_BLOCKS': [4, 4, 4, 4],
            'NUM_CHANNELS': [32, 64, 128, 256],
            'FUSE_METHOD': 'SUM',
        },
    },
    'w48': {
        'STAGE1': {
            'NUM_MODULES': 1,
            'NUM_BRANCHES': 1,
            'BLOCK': 'BOTTLENECK',
            'NUM_BLOCKS': [4],
            'NUM_CHANNELS': [64],
            'FUSE_METHOD': 'SUM',
        },
        'STAGE2': {
            'NUM_MODULES': 1,
            'NUM_BRANCHES': 2,
            'BLOCK': 'BASIC',
            'NUM_BLOCKS': [4, 4],
            'NUM_CHANNELS': [48, 96],
            'FUSE_METHOD': 'SUM',
        },
        'STAGE3': {
            'NUM_MODULES': 4,
            'NUM_BRANCHES': 3,
            'BLOCK': 'BASIC',
            'NUM_BLOCKS': [4, 4, 4],
            'NUM_CHANNELS': [48, 96, 192],
            'FUSE_METHOD': 'SUM',
        },
        'STAGE4': {
            'NUM_MODULES': 3,
            'NUM_BRANCHES': 4,
            'BLOCK': 'BASIC',
            'NUM_BLOCKS': [4, 4, 4, 4],
            'NUM_CHANNELS': [48, 96, 192, 384],
            'FUSE_METHOD': 'SUM',
        },
    },
}


def get_hrnet_backbone(variant: str = 'w48', pretrained: bool = False) -> HRNet:
    """Factory function to create HRNet backbone.

    Args:
        variant: HRNet variant ('w18', 'w32', 'w48')
        pretrained: Whether to load pretrained weights (not implemented yet)

    Returns:
        HRNet backbone model

    Example:
        >>> backbone = get_hrnet_backbone('w48')
        >>> x = torch.randn(1, 3, 512, 512)
        >>> outputs = backbone(x)
        >>> for i, out in enumerate(outputs):
        ...     print(f"Output {i}: {out.shape}")
        Output 0: torch.Size([1, 48, 128, 128])
        Output 1: torch.Size([1, 96, 64, 64])
        Output 2: torch.Size([1, 192, 32, 32])
        Output 3: torch.Size([1, 384, 16, 16])
    """
    variant = variant.lower()
    if variant not in HRNET_CONFIGS:
        raise ValueError(
            f"Unknown HRNet variant: {variant}. "
            f"Available variants: {list(HRNET_CONFIGS.keys())}"
        )

    config = HRNET_CONFIGS[variant]
    model = HRNet(config)

    if pretrained:
        # Placeholder for pretrained weight loading
        # In practice, you would load weights from a URL or local file
        import warnings
        warnings.warn(
            "Pretrained weights not implemented yet. "
            "Please load weights manually using model.load_state_dict()"
        )

    return model


def get_hrnet_output_channels(variant: str = 'w48') -> List[int]:
    """Get the output channels for a given HRNet variant.

    Args:
        variant: HRNet variant ('w18', 'w32', 'w48')

    Returns:
        List of output channels for each resolution
    """
    variant = variant.lower()
    if variant not in HRNET_CONFIGS:
        raise ValueError(
            f"Unknown HRNet variant: {variant}. "
            f"Available variants: {list(HRNET_CONFIGS.keys())}"
        )

    config = HRNET_CONFIGS[variant]
    # Output channels are the same as stage4 channels (with BasicBlock expansion=1)
    return config['STAGE4']['NUM_CHANNELS']


if __name__ == '__main__':
    # Test the HRNet backbone
    import torch

    print("Testing HRNet backbones...")

    for variant in ['w18', 'w32', 'w48']:
        print(f"\n{'='*50}")
        print(f"Testing HRNet-{variant.upper()}")
        print('='*50)

        model = get_hrnet_backbone(variant)
        model.eval()

        # Test input
        x = torch.randn(2, 3, 512, 512)

        with torch.no_grad():
            outputs = model(x)

        print(f"Input shape: {x.shape}")
        print(f"Output channels: {get_hrnet_output_channels(variant)}")
        for i, out in enumerate(outputs):
            print(f"Output {i}: {out.shape}")

        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")

    print("\nAll tests passed!")
