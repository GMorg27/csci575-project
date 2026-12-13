import numbers

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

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
        self.padded_shape: tuple = None
        self.argmax: np.ndarray = None
        self.count: np.ndarray = None
        self.pad_top: int = 0
        self.pad_left: int = 0

    def forward(self, X: np.ndarray, training: bool = True) -> np.ndarray:
        if X.ndim != 4:
            raise ValueError("Expected input sape (batch, channels, height, width)")

        batch_size, num_maps, img_h, img_w = X.shape
        self.input_shape = X.shape

        self.pad_top, pad_bottom, self.pad_left, pad_right, pad_value = self._get_padding(img_h, img_w)
        padded = np.pad(
            X,
            ((0,0), (0, 0), (self.pad_top, pad_bottom), (self.pad_left, pad_right)),
            constant_values=pad_value
        )
        self.padded_shape = padded.shape
        
        padded_h = img_h + self.pad_top + pad_bottom
        padded_w = img_w + self.pad_left + pad_right
        out_h = (padded_h - self.kernel_size) // self.stride + 1
        out_w = (padded_w - self.kernel_size) // self.stride + 1
        output = np.zeros((batch_size, num_maps, out_h, out_w))

        # Extract every kernel_size x kernel_size window as a view
        windows = sliding_window_view(
            padded, (self.kernel_size, self.kernel_size), axis=(2, 3)
        )[:, :, ::self.stride, ::self.stride]

        if self.pooling == "max":
            flat = windows.reshape(*windows.shape[:4], self.kernel_size ** 2)
            self.argmax = flat.argmax(axis=-1)
            output = flat.max(axis=-1)
        elif self.pooling == "average":
            # Exclude padded cells from the mean
            valid_mask = np.pad(
                np.ones((img_h, img_w)),
                ((self.pad_top, pad_bottom), (self.pad_left, pad_right)),
            )
            self.count = sliding_window_view(
                valid_mask, (self.kernel_size, self.kernel_size)
            )[::self.stride, ::self.stride].sum(axis=(-2, -1))
            output = windows.sum(axis=(-2, -1)) / self.count
        
        return output
    
    def backward(self, gradient: np.ndarray) -> np.ndarray:
        if self.input_shape is None:
            raise RuntimeError("forward() must be called before backward()")

        batch_size, num_maps = self.input_shape[:2]
        pad_h, pad_w = self.padded_shape[2:]
        out_h = (pad_h - self.kernel_size) // self.stride + 1
        out_w = (pad_w - self.kernel_size) // self.stride + 1
        expected_shape = (batch_size, num_maps, out_h, out_w)
        if gradient.shape != expected_shape:
            raise ValueError(f"Expected gradient shape {expected_shape}, got {gradient.shape}")

        if self.pooling == "max":
            # Absolute row/col of each window's max
            rows = (np.arange(out_h) * self.stride)[None, None, :, None] + self.argmax // self.kernel_size
            cols = (np.arange(out_w) * self.stride)[None, None, None, :] + self.argmax % self.kernel_size
            batch_idx = np.arange(batch_size)[:, None, None, None]
            map_idx = np.arange(num_maps)[None, :, None, None]
            flat_idx = ((batch_idx * num_maps + map_idx) * pad_h + rows) * pad_w + cols
            d_padded = np.bincount(
                flat_idx.ravel(), weights=gradient.ravel(), minlength=batch_size * num_maps * pad_h * pad_w
            ).reshape(batch_size, num_maps, pad_h, pad_w)
        elif self.pooling == "average":
            d_padded = np.zeros(self.padded_shape)
            share = gradient / self.count  # Each real cell gets grad / count
            for i in range(self.kernel_size):
                for j in range(self.kernel_size):
                    d_padded[
                        :,
                        :,
                        i:(i + self.stride * out_h):self.stride,
                        j:(j + self.stride * out_w):self.stride
                    ] += share

        H, W = self.input_shape[2:]
        return d_padded[:, :, self.pad_top:self.pad_top + H, self.pad_left:self.pad_left + W]

    def _get_padding(self, input_h: int, input_w: int) -> tuple:
        if self.padding == "same":
            out_h = int(np.ceil(input_h / self.stride))
            out_w = int(np.ceil(input_w / self.stride))
            pad_h = max(0, (out_h - 1) * self.stride + self.kernel_size - input_h)
            pad_w = max(0, (out_w - 1) * self.stride + self.kernel_size - input_w)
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
            out_h: int,
            out_w: int,
            valid_mask: np.ndarray,
            batch_idx: int,
            map_idx: int
    ) -> np.ndarray:
        img_h, img_w = image.shape
        output = np.zeros((out_h, out_w), dtype=float)

        for i in range(out_h):
            for j in range(out_w):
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
        