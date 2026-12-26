from abc import ABC, abstractmethod
import numpy as np


class OCRModel(ABC):
    name: str = "base"
    mode: str = "page"  # "page" | "line"

    def __init__(self, config: dict):
        self.config = config

    @abstractmethod
    def recognize_page(self, image: np.ndarray) -> str:
        ...

    def recognize_line(self, image: np.ndarray) -> str:
        raise NotImplementedError(f"{self.name} does not implement line mode")
