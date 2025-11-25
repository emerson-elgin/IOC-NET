import torch
import torch.nn as nn


class PhysicsGuidedLayer(nn.Module):
    """Physics-guided layer for underwater image formation model."""
    
    def __init__(self, channels=3):
        super().__init__()
        # Learnable parameters for underwater physics
        self.beta_r = nn.Parameter(torch.tensor([0.8]))
        self.beta_g = nn.Parameter(torch.tensor([0.5]))
        self.beta_b = nn.Parameter(torch.tensor([0.3]))
        
        self.veiling_light = nn.Parameter(torch.ones(1, channels, 1, 1) * 0.5)
        
    def forward(self, x, depth_map=None):
        """
        Apply underwater image formation model.
        I(x) = J(x) * t(x) + B * (1 - t(x))
        """
        if depth_map is None:
            # Estimate depth from image if not provided
            depth_map = torch.mean(x, dim=1, keepdim=True)
        
        # Transmission map (wavelength-dependent)
        t_r = torch.exp(-self.beta_r * depth_map)
        t_g = torch.exp(-self.beta_g * depth_map)
        t_b = torch.exp(-self.beta_b * depth_map)
        transmission = torch.cat([t_r, t_g, t_b], dim=1)
        
        # Scene radiance estimation
        radiance = (x - self.veiling_light * (1 - transmission)) / (transmission + 1e-6)
        radiance = torch.clamp(radiance, 0, 1)
        
        return radiance