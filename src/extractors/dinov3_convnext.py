import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

from src.extractors.base import BaseExtractor

MODEL_CONFIGS = {
    "dinov3_convnext_tiny": {
        "hf_name": "facebook/dinov3-convnext-tiny-pretrain-lvd1689m",
        "dim": 768,
    },
    "dinov3_convnext_small": {
        "hf_name": "facebook/dinov3-convnext-small-pretrain-lvd1689m",
        "dim": 768,
    },
    "dinov3_convnext_base": {
        "hf_name": "facebook/dinov3-convnext-base-pretrain-lvd1689m",
        "dim": 1024,
    },
    "dinov3_convnext_large": {
        "hf_name": "facebook/dinov3-convnext-large-pretrain-lvd1689m",
        "dim": 1536,
    }
}

class DINOv3ConvNeXtExtractor(BaseExtractor):

    def __init__(self, variant: str = "dinov3_convnext_tiny", device: str = "cpu"):
        super().__init__(device)

        if variant not in MODEL_CONFIGS:
            raise ValueError(
                f"Unknown variant '{variant}'. "
                f"Choose from: {list(MODEL_CONFIGS.keys())}"
            )

        cfg = MODEL_CONFIGS[variant]
        self.name = variant
        self._dim = cfg["dim"]

        print(f"Loading {variant} from HuggingFace ({cfg['hf_name']})...")
        self.processor = AutoImageProcessor.from_pretrained(cfg["hf_name"])
        self.model = AutoModel.from_pretrained(
            cfg["hf_name"],
            device_map=device if device != "cpu" else None,
        )
        self.model.eval()

        # freeze all weights
        for param in self.model.parameters():
            param.requires_grad = False

    @property
    def embedding_dim(self) -> int:
        return self._dim

    def extract(self, images: list[Image.Image]) -> np.ndarray:

        inputs = self.processor(images=images, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.inference_mode():
            outputs = self.model(**inputs)
            embeddings = outputs.pooler_output

        embeddings = F.normalize(embeddings, dim=-1)
        return embeddings.cpu().float().numpy()
