import torch
from torch.utils.data import Dataset
from pathlib import Path
from PIL import Image
import numpy as np


class PairedUnderwaterDataset(Dataset):
    """Dataset for paired underwater and ground-truth images."""
    
    def __init__(self, underwater_dir, gt_dir, transform=None):
        self.underwater_dir = Path(underwater_dir)
        self.gt_dir = Path(gt_dir)
        self.transform = transform
        self.image_files = sorted(list(self.underwater_dir.glob("*.png")) + 
                                 list(self.underwater_dir.glob("*.jpg")))
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        # Load underwater image
        underwater_path = self.image_files[idx]
        underwater_img = Image.open(underwater_path).convert('RGB')
        
        # Load corresponding ground-truth
        gt_path = self.gt_dir / underwater_path.name
        gt_img = Image.open(gt_path).convert('RGB')
        
        if self.transform:
            underwater_img = self.transform(underwater_img)
            gt_img = self.transform(gt_img)
        
        return {
            'underwater': underwater_img,
            'gt': gt_img,
            'filename': underwater_path.name
        }