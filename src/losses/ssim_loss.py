import torch
import torch.nn as nn
import torch.nn.functional as F


class SSIMLoss(nn.Module):
    """Structural Similarity Index loss."""
    
    def __init__(self, window_size=11):
        super().__init__()
        self.window_size = window_size
    
    def forward(self, pred, target):
        # Simplified SSIM calculation
        mu_pred = F.avg_pool2d(pred, self.window_size, 1, self.window_size//2)
        mu_target = F.avg_pool2d(target, self.window_size, 1, self.window_size//2)
        
        mu_pred_sq = mu_pred ** 2
        mu_target_sq = mu_target ** 2
        mu_pred_target = mu_pred * mu_target
        
        sigma_pred_sq = F.avg_pool2d(pred**2, self.window_size, 1, self.window_size//2) - mu_pred_sq
        sigma_target_sq = F.avg_pool2d(target**2, self.window_size, 1, self.window_size//2) - mu_target_sq
        sigma_pred_target = F.avg_pool2d(pred*target, self.window_size, 1, self.window_size//2) - mu_pred_target
        
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2
        
        ssim_map = ((2*mu_pred_target + C1)*(2*sigma_pred_target + C2)) /                    ((mu_pred_sq + mu_target_sq + C1)*(sigma_pred_sq + sigma_target_sq + C2))
        
        return 1 - ssim_map.mean()