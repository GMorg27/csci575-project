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

        self.input_shape: tuple = None
        self.max_indices: np.ndarray = None
        self.pad_top: int = 0
        self.pad_left: int = 0

    def forward(self, X: np.ndarray, training: bool = True) -> np.ndarray:
        if X.ndim != 4:
            raise ValueError("Expected input sape (batch, channels, height, width)")

        batch_size, num_maps, img_h, img_w = X.shape
        self.input_shape = X.shape

        self.pad_top, pad_bottom, self.pad_left, pad_right, pad_value = self._get_padding(img_h, img_w)
        padded_h = img_h + self.pad_top + pad_bottom
        padded_w = img_w + self.pad_left + pad_right
        output_h = (padded_h - self.kernel_size) // self.stride + 1
        output_w = (padded_w - self.kernel_size) // self.stride + 1
        output = np.zeros((batch_size, num_maps, output_h, output_w))

        valid_mask = np.pad(
            np.ones((img_h, img_w)),
            ((self.pad_top, pad_bottom), (self.pad_left, pad_right)),
            constant_values=0
        )
        if self.pooling == "max":
            self.max_indices = np.zeros(
                (batch_size, num_maps, output_h, output_w, 2),
                dtype=np.intp
            )

        for b in range(batch_size):
            for m in range(num_maps):
                padded_map = np.pad(
                    X[b, m],
                    ((self.pad_top, pad_bottom), (self.pad_left, pad_right)),
                    constant_values=pad_value
                )
            output[b, m] = self._apply_filter(padded_map, output_h, output_w, valid_mask, b, m)
        
        return output
    
    def backward(self, gradient: np.ndarray) -> np.ndarray:
        if self.input_shape is None:
            raise RuntimeError("forward() must be called before backward()")

        batch_size, num_maps, img_h, img_w = self.input_shape
        output_h = (img_h - self.kernel_size) // self.stride + 1
        output_w = (img_w - self.kernel_size) // self.stride + 1
        expected_shape = (batch_size, num_maps, output_h, output_w)
        if gradient.shape != expected_shape:
            raise ValueError(f"Expected gradient shape {expected_shape}, got {gradient.shape}")

        input_grad = np.zeros(self.input_shape)
        for b in range(batch_size):
            for m in range(num_maps):
                for i in range(output_h):
                    for j in range(output_w):
                        grad = gradient[b, m, i, j]

                        h = i * self.stride - self.pad_top
                        w = j * self.stride - self.pad_left
                        h_start = max(h, 0)
                        w_start = max(w, 0)
                        h_end = min(h + self.kernel_size, img_h)
                        w_end = min(w + self.kernel_size, img_w)

                        if self.pooling == "max":
                            max_h, max_w = self.max_indices[b, m, i, j]
                            input_grad[b, m, max_h, max_w] += grad
                        elif self.pooling == "average":
                            count = (h_end - h_start) * (w_end - w_start)
                            if count > 0:
                                input_grad[
                                    b, m, h_start:h_end, w_start:w_end
                                ] += grad / count

        return input_grad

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

            pad_value = -np.inf if self.pooling == "max" else 0
            return pad_top, pad_bottom, pad_left, pad_right, pad_value
        elif self.padding == "valid":
            return 0, 0, 0, 0, 0

    def _apply_filter(
            self,
            image: np.ndarray,
            output_h: int,
            output_w: int,
            valid_mask: np.ndarray,
            batch_idx: int,
            map_idx: int
    ) -> np.ndarray:
        img_h, img_w = image.shape
        output = np.zeros((output_h, output_w), dtype=float)

        for i in range(output_h):
            for j in range(output_w):
                h = i * self.stride
                w = j * self.stride

                region = image[h:h+self.kernel_size, w:w+self.kernel_size]
                mask = valid_mask[h:h+self.kernel_size, w:w+self.kernel_size]

                if self.pooling == "max":
                    max_idx = np.unravel_index(np.argmax(region), region.shape)
                    output[i, j] = region[max_idx]
                    # Convert padded coordinates to original coordinates
                    self.max_indices[batch_idx, map_idx, i, j] = (
                        h + max_idx[0] - self.pad_top, w + max_idx[1] - self.pad_left
                    )
                elif self.pooling == "average":
                    count = np.sum(mask)
                    if count > 0:
                        output[i, j] = np.sum(region * mask) / count

        return output

    def _initialize_params(self, pooling: str, kernel_size: int, stride: int, padding: str):
        if isinstance(pooling, str):
            self.pooling = pooling.lower()
        elif "pooling" in self.config and isinstance(self.config["pooling"], str):
            self.pooling = self.config["pooling"].lower()
        else:
            raise ValueError("Pooling layer pooling config not valid")
        if self.pooling not in SUPPORTED_POOLINGS:
            raise ValueError(f"Pooling {self.pooling} not supported")

        if isinstance(kernel_size, int) and kernel_size > 0:
            self.kernel_size = kernel_size
        elif "kernel_size" in self.config and isinstance(self.config["kernel_size"], int) and self.config["kernel_size"] > 0:
            self.kernel_size = self.config["kernel_size"]
        else:
            raise ValueError("Pooling layer kernel_size config not valid")

        if isinstance(stride, int) and stride > 0:
            self.stride = stride
        elif "stride" in self.config and isinstance(self.config["stride"], int) and self.config["stride"] > 0:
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
        