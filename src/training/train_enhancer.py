import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
import yaml


def train_enhancer(config_path):
    """Train the image enhancement model."""
    # Load config
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    # Setup model, data, optimizer
    # TODO: Implement training loop
    
    print(f"Training with config: {config['experiment_name']}")
    pass


if __name__ == "__main__":
    train_enhancer("configs/train_config.yaml")