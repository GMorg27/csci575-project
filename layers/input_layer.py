import numbers

import cv2
import numpy as np

from layers.config import layer_config
from layers.layer import Layer


def is_image_path(path: str) -> bool:
    return cv2.haveImageReader(path)


class InputLayer(Layer):
    def __init__(self, width: int = None, height: int = None):
        self.config: dict = layer_config.get_input_config()
        self.width: int = 0
        self.height: int = 0

        self._initialize_params(width, height)

    def forward(self, path: str) -> np.ndarray:
        # Load image
        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Could not load image {path}")

        # Resize image
        h, w = image.shape
        scale = min(self.width / w, self.height / h)
        new_w = max(1, round(w * scale))
        new_h = max(1, round(h * scale))
        resized = cv2.resize(
            image,
            (new_w, new_h),
            interpolation=cv2.INTER_AREA if scale > 1 else cv2.INTER_LINEAR
        )

        # Center resized image within dimensions
        canvas = np.zeros((self.height, self.width), dtype=np.uint8)
        x = (self.width - new_w) // 2
        y = (self.height - new_h) // 2
        canvas[y:y+new_h, x:x+new_w] = resized

        # Normalize pixel intensities
        canvas = canvas.astype(np.float32) / 255.0

        return canvas

    def backward(self, gradient: np.ndarray) -> np.ndarray:
        return gradient

    def _initialize_params(self, width: int, height: int):
        if isinstance(width, numbers.Integral) and width > 0:
            self.width = width
        elif "width" in self.config and isinstance(self.config["width"], numbers.Integral) and self.config["width"] > 0:
            self.width = self.config["width"]
        else:
            raise ValueError("Input layer width config not valid")

        if isinstance(height, numbers.Integral) and height > 0:
            self.height = height
        elif "height" in self.config and isinstance(self.config["height"], numbers.Integral) and self.config["height"] > 0:
            self.height = self.config["height"]
        else:
            raise ValueError("Input layer height config not valid")
