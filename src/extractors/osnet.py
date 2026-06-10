"""
variants:
    osnet_x0_25 (0.2M params): baseline used in cv-annotator
    osnet_x1_0 (2.2M params): stronger version
"""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from src.extractors.base import BaseExtractor

OSNET_TRANSFORM = transforms.Compose([
    transforms.Resize((256, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


class OSNetExtractor(BaseExtractor):

    def __init__(self, variant: str = "osnet_x1_0", device: str = "cpu"):
        super().__init__(device)
        self.name = variant  # osnet_x1_0/osnet_x0_25

        import torchreid

        print(f"Loading {variant}...")
        self.model = torchreid.models.build_model(
            name=variant,
            num_classes=751, 
            pretrained=True,
        )
        self.model.eval().to(device)

        for param in self.model.parameters():
            param.requires_grad = False

    @property
    def embedding_dim(self) -> int:
        return 512

    def extract(self, images: list[Image.Image]) -> np.ndarray:
        tensors = torch.stack([
            OSNET_TRANSFORM(img.convert("RGB")) for img in images
        ]).to(self.device)

        with torch.inference_mode():
            embeddings = self.model(tensors) 

        embeddings = F.normalize(embeddings, dim=-1)
        return embeddings.cpu().float().numpy()