import numbers

import numpy as np
from numpy.random import Generator

from layers.config import layer_config
from layers.trainable_layer import TrainableLayer


SUPPORTED_PADDINGS = ("same", "valid")


class ConvolutionalLayer(TrainableLayer):
    def __init__(
        self,
        input_channels: int,
        num_filters: int = None,
        kernel_size: int = None,
        stride: int = None,
        padding: str = None,
        random_state: int = 42,
        default_kernel: np.ndarray = None
    ):
        self.config: dict = layer_config.get_convolutional_config()
        self.input_channels: int = input_channels
        self.num_filters: int = 0
        self.kernel_size: int = 0
        self.stride: int = 0
        self.padding: str = ""

        self._initialize_params(num_filters, kernel_size, stride, padding)

        self.rng: Generator = np.random.default_rng(seed=random_state)
        self.filters: np.ndarray = self.rng.standard_normal(
            (self.num_filters, self.input_channels, self.kernel_size, self.kernel_size)
        ) * self._get_initialization_factor(self.input_channels, self.kernel_size)
        self.biases: np.ndarray = np.zeros(self.num_filters)

        # Initialize each kernel for testing purposes
        if default_kernel is not None:
            h, w = default_kernel.shape
            if h == w:
                self.kernel_size = h
                self.filters: np.ndarray = np.zeros(
                    (self.num_filters, self.input_channels, self.kernel_size, self.kernel_size)
                )
                for i in range(self.num_filters):
                    for c in range(self.input_channels):
                        self.filters[i, c] = default_kernel

        self.input_shape: tuple = None
        self.padded_input: np.ndarray = None
        self.d_filters: np.ndarray = np.zeros_like(self.filters)
        self.d_biases: np.ndarray = np.zeros_like(self.biases)

    def forward(self, X: np.ndarray, training: bool = True) -> np.ndarray:
        if X.ndim != 4:
            raise ValueError("Expected input shape (batch, channels, height, width)")
        
        batch_size, channels = X.shape[:2]
        if channels != self.input_channels:
            raise ValueError(f"Expected {self.input_channels} input channels, got {channels}")

        self.input_shape = X.shape
        self.padded_input = self._apply_padding(X)
        output_h, output_w = self._get_output_shape()
        output = np.zeros((batch_size, self.num_filters, output_h, output_w))

        for b in range(batch_size):
            for f in range(self.num_filters):
                output[b, f] = self._apply_filter(
                    self.filters[f], self.biases[f], self.padded_input[b], output_h, output_w
                )
        return output

    def backward(self, gradient: np.ndarray) -> np.ndarray:
        if self.input_shape is None or self.padded_input is None:
            raise RuntimeError("forward() must be called before backward()")

        output_h, output_w = self._get_output_shape()
        expected_shape = (
            self.input_shape[0],
            self.num_filters,
            output_h,
            output_w
        )
        if gradient.shape != expected_shape:
            raise ValueError(f"Expected gradient shape {expected_shape}, got {gradient.shape}")

        # Initialize gradients w.r.t. each kernel, each bias, and the padded input
        d_filters = np.zeros_like(self.filters)
        d_biases = np.zeros_like(self.biases)
        d_padded_input = np.zeros_like(self.padded_input, dtype=float)
        batch_size = self.input_shape[0]

        # Compute gradients
        for b in range(batch_size):
            for f in range(self.num_filters):
                for i in range(output_h):
                    for j in range(output_w):
                        grad = gradient[b, f, i, j]
                        h = i * self.stride
                        w = j * self.stride

                        region = self.padded_input[
                            b, :, h:h+self.kernel_size, w:w+self.kernel_size
                        ]
                        d_filters[f] += grad * region
                        d_biases[f] += grad
                        d_padded_input[
                            b, :, h:h+self.kernel_size, w:w+self.kernel_size
                        ] += grad * self.filters[f]

        self.d_filters = d_filters
        self.d_biases = d_biases

        # Remove padding from the gradient
        input_h, input_w = self.input_shape[2:]
        padded_h, padded_w = self.padded_input.shape[2:]
        pad_h = padded_h - input_h
        pad_w = padded_w - input_w
        pad_top = pad_h // 2
        pad_left = pad_w // 2
        return d_padded_input[
            :, :, pad_top:pad_top + input_h, pad_left:pad_left + input_w
        ]

    def get_parameters(self) -> dict:
        return {
            "weights": self.filters,
            "biases": self.biases
        }
        
    def get_gradients(self) -> dict:
        return {
            "weights": self.d_filters,
            "biases": self.d_biases
        }

    def _apply_padding(self, X: np.ndarray) -> np.ndarray:
        if self.padding == "same":
            h, w = self.input_shape[2:]
            output_h = int(np.ceil(h / self.stride))
            output_w = int(np.ceil(w / self.stride))
            pad_h = max(0, (output_h - 1) * self.stride + self.kernel_size - h)
            pad_w = max(0, (output_w - 1) * self.stride + self.kernel_size - w)
            pad_top = pad_h // 2
            pad_bottom = pad_h - pad_top
            pad_left = pad_w // 2
            pad_right = pad_w - pad_left
            return np.pad(
                X,
                ((0, 0), (0,0), (pad_top, pad_bottom), (pad_left, pad_right))
            )
        elif self.padding == "valid":
            return X

    def _apply_filter(
        self,
        kernel: np.ndarray,
        bias: float,
        image: np.ndarray,
        output_h: int,
        output_w: int
    ) -> np.ndarray:
        img_h, img_w = image.shape[1:]
        output = np.zeros((output_h, output_w), dtype=float)

        for i in range(output_h):
            for j in range(output_w):
                h = i * self.stride
                w = j * self.stride
                region = image[
                    :, h:h + self.kernel_size, w:w + self.kernel_size
                ]
                output[i, j] = np.sum(region * kernel) + bias

        return output

    def _get_output_shape(self) -> tuple:
        return (
            self.padded_input.shape[2] - self.kernel_size // self.stride + 1,
            self.padded_input.shape[3] - self.kernel_size // self.stride + 1
        )

    def _get_initialization_factor(self, input_channels: int, kernel_size: int, method: str = "he") -> float:
        fan_in = input_channels * kernel_size ** 2
        if method == "he":
            return np.sqrt(2.0 / fan_in)
        return 1.0

    def _initialize_params(self, num_filters: int, kernel_size: int, stride: int, padding: str):
        if isinstance(num_filters, int) and num_filters > 0:
            self.num_filters = num_filters
        elif "num_filters" in self.config and isinstance(self.config["num_filters"], int) and self.config["num_filters"] > 0:
            self.num_filters = self.config["num_filters"]
        else:
            raise ValueError("Convolutional layer num_filters config not valid")

        if isinstance(kernel_size, int) and kernel_size > 0:
            self.kernel_size = kernel_size
        elif "kernel_size" in self.config and isinstance(self.config["kernel_size"], int) and self.config["kernel_size"] > 0:
            self.kernel_size = self.config["kernel_size"]
        else:
            raise ValueError("Convolutional layer kernel_size config not valid")
        if self.kernel_size % 2 == 0:
            raise ValueError("Convolutional layer kernel_size should be odd")

        if isinstance(stride, int) and stride > 0:
            self.stride = stride
        elif "stride" in self.config and isinstance(self.config["stride"], int) and self.config["stride"] > 0:
            self.stride = self.config["stride"]
        else:
            raise ValueError("Convolutional layer stride config not valid")

        if isinstance(padding, str) and padding:
            self.padding = padding.lower()
        elif "padding" in self.config and isinstance(self.config["padding"], str) and self.config["padding"]:
            self.padding = self.config["padding"].lower()
        else:
            raise ValueError("Convolutional layer padding config not valid")
        if self.padding not in SUPPORTED_PADDINGS:
            raise ValueError(f"Padding {self.padding} not supported")
