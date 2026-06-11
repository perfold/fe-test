from src.extractors.dinov3_convnext import DINOv3ConvNeXtExtractor
from src.extractors.resnet18 import ResNet18Extractor
from src.extractors.osnet import OSNetExtractor


def get_extractor(name: str, device: str = "cpu"):
    if name == "osnet_x0_25":
        return OSNetExtractor(variant="osnet_x0_25", device=device)
    elif name == "osnet_x1_0":
        return OSNetExtractor(variant="osnet_x1_0", device=device)
    elif name == "resnet18":
        return ResNet18Extractor(device=device)
    elif name == "dinov3_convnext_tiny":
        return DINOv3ConvNeXtExtractor(variant="dinov3_convnext_tiny", device=device)
    elif name == "dinov3_convnext_small":
        return DINOv3ConvNeXtExtractor(variant="dinov3_convnext_small", device=device)
    elif name == "dinov3_convnext_base":
        return DINOv3ConvNeXtExtractor(variant="dinov3_convnext_base", device=device)
    elif name == "dinov3_convnext_large":
        return DINOv3ConvNeXtExtractor(variant="dinov3_convnext_large", device=device)
    else:
        raise ValueError(f"Unknown extractor '{name}'. Check config.yaml.")