import numbers

import numpy as np

from layers.config import layer_config
from layers.layer import Layer


SUPPORTED_POOLINGS = ("max", "average")
SUPPORTED_PADDINGS = ("same", "valid")


class PoolingLayer(Layer):
    def __init__(self, pooling: str = None, kernel_size: int = None, stride: int = None, padding: str = None):
        self.config = layer_config.get_pooling_config()
        self.pooling: str = ""
        self.kernel_size: int = 0
        self.stride: int = 0
        self.padding: str = ""

        self._initialize_params(pooling, kernel_size, stride, padding)

    def forward(self, feature_maps: np.ndarray) -> np.ndarray:
        num_maps, img_h, img_w = feature_maps.shape
        pad_top, pad_bottom, pad_left, pad_right, pad_value = self._get_padding(img_h, img_w)
        padded_h = img_h + pad_top + pad_bottom
        padded_w = img_w + pad_left + pad_right
        output_h = (padded_h - self.kernel_size) // self.stride + 1
        output_w = (padded_w - self.kernel_size) // self.stride + 1
        output = np.zeros((num_maps, output_h, output_w))

        for i in range(num_maps):
            padded_map = np.pad(
                feature_maps[i],
                ((pad_top, pad_bottom), (pad_left, pad_right)),
                constant_values=pad_value
            )
            output[i] = self._apply_filter(padded_map, output_h, output_w)
        return output
    
    def backward(self, gradient: np.ndarray) -> np.ndarray:
        pass # TODO

    def _get_padding(self, input_h: int, input_w: int) -> tuple:
        if self.padding == "same":
            output_h = int(np.ceil(input_h / self.stride))
            output_w = int(np.ceil(input_w / self.stride))
            pad_h = max(0, (output_h - 1) * self.stride + self.kernel_size - input_h)
            pad_w = max(0, (output_w - 1) * self.stride + self.kernel_size - input_w)
            pad_top = pad_h // 2
            pad_bottom = pad_h - pad_top
            pad_left = pad_w // 2
            pad_right = pad_w - pad_left
            return pad_top, pad_bottom, pad_left, pad_right, -np.inf
        elif self.padding == "valid":
            return 0, 0, 0, 0, 0

    def _apply_filter(self, image: np.ndarray, output_h: int, output_w: int) -> np.ndarray:
        img_h, img_w = image.shape
        output = np.zeros((output_h, output_w), dtype=float)
        h = 0
        i = 0
        while h <= img_h - self.kernel_size:
            w = 0
            j = 0
            while w <= img_w - self.kernel_size:
                region = image[h:h+self.kernel_size, w:w+self.kernel_size]
                output[i][j] = self._pool_region(region)
                w += self.stride
                j += 1
            h += self.stride
            i += 1
        return output

    def _pool_region(self, region: np.ndarray) -> float:
        if self.pooling == "max":
            return np.max(region)
        elif self.pooling == "average":
            return np.average(region)

    def _initialize_params(self, pooling: str, kernel_size: int, stride: int, padding: str):
        if isinstance(pooling, str):
            self.pooling = pooling.lower()
        elif "pooling" in self.config and isinstance(self.config["pooling"], str):
            self.pooling = self.config["pooling"].lower()
        else:
            raise ValueError("Pooling layer pooling config not valid")
        if self.pooling not in SUPPORTED_POOLINGS:
            raise ValueError(f"Pooling {self.pooling} not supported")

        if isinstance(kernel_size, numbers.Integral) and kernel_size > 0:
            self.kernel_size = kernel_size
        elif "kernel_size" in self.config and isinstance(self.config["kernel_size"], numbers.Integral) and self.config["kernel_size"] > 0:
            self.kernel_size = self.config["kernel_size"]
        else:
            raise ValueError("Pooling layer kernel_size config not valid")

        if isinstance(stride, numbers.Integral) and stride > 0:
            self.stride = stride
        elif "stride" in self.config and isinstance(self.config["stride"], numbers.Integral) and self.config["stride"] > 0:
            self.stride = self.config["stride"]
        else:
            raise ValueError("Pooling layer stride config not valid")

        if isinstance(padding, str) and padding:
            self.padding = padding.lower()
        elif "padding" in self.config and isinstance(self.config["padding"], str) and self.config["padding"]:
            self.padding = self.config["padding"].lower()
        else:
            raise ValueError("Pooling layer padding config not valid")
        if self.padding not in SUPPORTED_PADDINGS:
            raise ValueError(f"Padding {self.padding} not supported")
        