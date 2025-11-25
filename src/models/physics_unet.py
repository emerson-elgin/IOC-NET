import torch
import torch.nn as nn
from .unet_base import UNetBase
from .physics_layer import PhysicsGuidedLayer


class PhysicsUNet(nn.Module):
    """U-Net with physics-guided processing."""
    
    def __init__(self, in_channels=3, out_channels=3):
        super().__init__()
        self.unet = UNetBase(in_channels, out_channels)
        self.physics_layer = PhysicsGuidedLayer(channels=out_channels)
        
    def forward(self, x):
        # Initial enhancement with U-Net
        enhanced = self.unet(x)
        
        # Physics-guided refinement
        refined = self.physics_layer(enhanced)
        
        return refined