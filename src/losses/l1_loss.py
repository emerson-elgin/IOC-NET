import torch
import torch.nn as nn


class L1Loss(nn.Module):
    """L1 loss for image reconstruction."""
    
    def __init__(self):
        super().__init__()
        self.loss = nn.L1Loss()
    
    def forward(self, pred, target):
        return self.loss(pred, target)