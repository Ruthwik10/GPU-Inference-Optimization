import torch
from torchvision.models import efficientnet_b0

def load_model(device="cuda"):
    """
    Load EfficientNet-B0 pretrained on ImageNet.
    """
    model = efficientnet_b0(weights="IMAGENET1K_V1")
    model.eval().to(device)
    return model
