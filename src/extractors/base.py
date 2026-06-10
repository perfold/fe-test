from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
from PIL import Image


class BaseExtractor(ABC):
    name: str = "base"  # used for cache filenames

    def __init__(self, device: str = "cpu"):
        self.device = device

    @abstractmethod
    def extract(self, images: list[Image.Image]) -> np.ndarray:
        ...

    @property
    @abstractmethod
    def embedding_dim(self) -> int:
        ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(device={self.device})"
