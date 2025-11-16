import torch
import torch.nn as nn


class CenterNetHead(nn.Module):
    """CenterNet detection head."""
    
    def __init__(self, 
                 in_channels: int,
                 head_conv: int = 64,
                 num_classes: int = 1):
        """
        Initialize CenterNet head.
        
        Args:
            in_channels: Number of input channels from backbone
            head_conv: Number of channels in intermediate conv layer
            num_classes: Number of object classes
        """
        super().__init__()
        
        self.heatmap = nn.Sequential(
            nn.Conv2d(in_channels, head_conv, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_conv, num_classes, kernel_size=1, stride=1, padding=0, bias=True)
        )
        
        self.wh = nn.Sequential(
            nn.Conv2d(in_channels, head_conv, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_conv, 2, kernel_size=1, stride=1, padding=0, bias=True)
        )
        
        self.offset = nn.Sequential(
            nn.Conv2d(in_channels, head_conv, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_conv, 2, kernel_size=1, stride=1, padding=0, bias=True)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with special bias for heatmap."""
        for head in [self.heatmap, self.wh, self.offset]:
            for m in head.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.normal_(m.weight, std=0.001)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
        
        self.heatmap[-1].bias.data.fill_(-2.19)
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Feature map from backbone
            
        Returns:
            Dictionary with keys: 'heatmap', 'wh', 'offset'
        """
        heatmap = torch.sigmoid(self.heatmap(x))
        wh = self.wh(x)
        offset = self.offset(x)
        
        return {
            'heatmap': heatmap,
            'wh': wh,
            'offset': offset
        }


class UpsampleLayer(nn.Module):
    """Upsampling layer with deconvolution."""
    
    def __init__(self, in_channels: int, out_channels: int, scale_factor: int = 2):
        super().__init__()
        
        self.deconv = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=4,
            stride=scale_factor,
            padding=1,
            output_padding=0,
            bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        x = self.deconv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x
