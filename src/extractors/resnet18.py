import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

from src.extractors.base import BaseExtractor

# imagenet norm
IMAGENET_TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


class ResNet18Extractor(BaseExtractor):

    name = "resnet18"

    def __init__(self, device: str = "cpu", pretrained: bool = True):
        super().__init__(device)

        print("Loading ResNet18...")
        backbone = models.resnet18(
            weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        )

        self.model = nn.Sequential(*list(backbone.children())[:-1])
        self.model.eval().to(device)

        for param in self.model.parameters():
            param.requires_grad = False

    @property
    def embedding_dim(self) -> int:
        return 512

    def extract(self, images: list[Image.Image]) -> np.ndarray:
        tensors = torch.stack([IMAGENET_TRANSFORM(img.convert("RGB")) for img in images])
        tensors = tensors.to(self.device)

        with torch.inference_mode():
            out = self.model(tensors)      
            embeddings = out.squeeze(-1).squeeze(-1)  

        embeddings = F.normalize(embeddings, dim=-1)
        return embeddings.cpu().float().numpy()
