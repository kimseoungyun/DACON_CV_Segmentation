import torch
from .model import UNet_ResNet34


def load_model(weights=None):
    net = UNet_ResNet34(num_classes=1, weights=None)
    if weights:
        state = torch.load(weights, map_location="cpu", weights_only=True)
        net.load_state_dict(state, strict=True)
    return net.cpu()
