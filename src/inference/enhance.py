import torch
from pathlib import Path
from PIL import Image


def enhance_image(model, image_path, output_path):
    """Enhance a single underwater image."""
    # Load and preprocess image
    image = Image.open(image_path).convert('RGB')
    
    # Run inference
    with torch.no_grad():
        enhanced = model(image)
    
    # Save result
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # TODO: Implement full inference pipeline
    pass