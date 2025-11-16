import torch
import torch.nn as nn
from typing import Dict

from .backbone_resnet18 import ResNet18Backbone, SimpleCNN
from .centernet_head import CenterNetHead, UpsampleLayer


class CenterNetSmall(nn.Module):
    """Small CenterNet model for event-based drone detection."""
    
    def __init__(self,
                 input_channels: int = 5,
                 num_classes: int = 1,
                 backbone_type: str = 'resnet18',
                 head_conv: int = 64,
                 output_stride: int = 4):
        """
        Initialize CenterNet model.
        
        Args:
            input_channels: Number of input channels (voxel bins)
            num_classes: Number of object classes
            backbone_type: Type of backbone ('resnet18' or 'simple')
            head_conv: Number of channels in head conv layers
            output_stride: Output stride relative to input
        """
        super().__init__()
        
        self.input_channels = input_channels
        self.num_classes = num_classes
        self.output_stride = output_stride
        
        if backbone_type == 'resnet18':
            self.backbone = ResNet18Backbone(in_channels=input_channels)
            backbone_out_channels = 512
        elif backbone_type == 'simple':
            self.backbone = SimpleCNN(in_channels=input_channels)
            backbone_out_channels = 128
        else:
            raise ValueError(f"Unknown backbone type: {backbone_type}")
        
        self.upsample1 = UpsampleLayer(backbone_out_channels, 256, scale_factor=2)
        self.upsample2 = UpsampleLayer(256, 128, scale_factor=2)
        self.upsample3 = UpsampleLayer(128, 64, scale_factor=2)
        
        self.head = CenterNetHead(
            in_channels=64,
            head_conv=head_conv,
            num_classes=num_classes
        )
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (B, C, H, W)
            
        Returns:
            Dictionary with keys: 'heatmap', 'wh', 'offset'
        """
        features = self.backbone(x)
        
        x = features[-1]
        
        x = self.upsample1(x)
        x = self.upsample2(x)
        x = self.upsample3(x)
        
        outputs = self.head(x)
        
        return outputs
    
    def freeze_backbone(self):
        """Freeze backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self):
        """Unfreeze backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = True


def build_centernet(config: Dict) -> CenterNetSmall:
    """
    Build CenterNet model from config.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        CenterNet model
    """
    model_config = config.get('model', {})
    
    return CenterNetSmall(
        input_channels=model_config.get('input_channels', 5),
        num_classes=model_config.get('num_classes', 1),
        backbone_type=model_config.get('backbone', 'resnet18'),
        head_conv=64,
        output_stride=model_config.get('output_stride', 4)
    )
