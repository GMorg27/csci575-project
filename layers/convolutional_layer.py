import numbers

import numpy as np
from numpy.random import Generator

from layers.config import layer_config
from layers.trainable_layer import TrainableLayer


SUPPORTED_PADDINGS = ("same", "valid")


class ConvolutionalLayer(TrainableLayer):
    def __init__(
        self,
        num_filters: int = None,
        kernel_size: int = None,
        stride: int = None,
        padding: str = None,
        random_state: int = 42,
        default_kernel: np.ndarray = None
    ):
        self.config: dict = layer_config.get_convolutional_config()
        self.num_filters: int = 0
        self.kernel_size: int = 0
        self.stride: int = 0
        self.padding: str = ""

        self._initialize_params(num_filters, kernel_size, stride, padding)

        self.rng: Generator = np.random.default_rng(seed=random_state)
        self.filters: np.ndarray = self.rng.standard_normal(
            (self.num_filters, self.kernel_size, self.kernel_size)
        ) * self._get_initialization_factor(self.kernel_size)
        self.biases: np.ndarray = np.zeros(self.num_filters)

        self.input_shape: tuple = None
        self.padded_input: np.ndarray = None
        self.d_filters: np.ndarray = np.zeros_like(self.filters)
        self.d_biases: np.ndarray = np.zeros_like(self.biases)
        self.batch_d_filters: np.ndarray = np.zeros_like(self.d_filters)
        self.batch_d_biases: np.ndarray = np.zeros_like(self.d_biases)

        # Initialize each kernel for testing purposes
        if default_kernel is not None:
            h, w = default_kernel.shape
            if h == w:
                self.kernel_size = h
                self.filters: np.ndarray = np.zeros((self.num_filters, self.kernel_size, self.kernel_size))
                for i in range(self.num_filters):
                    self.filters[i] = default_kernel

    def forward(self, image: np.ndarray) -> np.ndarray:
        self.padded_input = self._apply_padding(image)
        output_h = (self.padded_input.shape[0] - self.kernel_size) // self.stride + 1
        output_w = (self.padded_input.shape[1] - self.kernel_size) // self.stride + 1
        output = np.zeros((self.num_filters, output_h, output_w))
        for i in range(self.num_filters):
            output[i] = self._apply_filter(self.filters[i], self.biases[i], self.padded_input, output_h, output_w)
        return output

    def backward(self, gradient: np.ndarray) -> np.ndarray:
        if self.input_shape is None or self.padded_input is None:
            raise RuntimeError("forward() must be called before backward()")

        if gradient.ndim != 3 or gradient.shape[0] != self.num_filters:
            raise ValueError("Invalid gradient shape")

        # Initialize gradients w.r.t. each kernel, each bias, and the padded input
        d_filters = np.zeros_like(self.filters)
        d_biases = np.zeros_like(self.biases)
        d_padded_input = np.zeros_like(self.padded_input, dtype=float)

        # Compute gradients
        output_h, output_w = gradient.shape[1:]
        for k in range(self.num_filters):
            for i in range(output_h):
                for j in range(output_w):
                    grad = gradient[k, i, j]
                    h = i * self.stride
                    w = j * self.stride

                    region = self.padded_input[h:h+self.kernel_size, w:w+self.kernel_size]
                    d_filters[k] += grad * region
                    d_biases[k] += grad
                    d_padded_input[
                        h:h+self.kernel_size,
                        w:w+self.kernel_size
                    ] += grad * self.filters[k]

        self.d_filters = d_filters
        self.d_biases = d_biases

        # Remove padding from the gradient
        input_h, input_w = self.input_shape
        padded_h, padded_w = self.padded_input.shape
        pad_h = padded_h - input_h
        pad_w = padded_w - input_w
        pad_top = pad_h // 2
        pad_left = pad_w // 2
        return d_padded_input[
            pad_top:pad_top + input_h,
            pad_left:pad_left + input_w
        ]

    def zero_gradients(self):
        self.batch_d_filters.fill(0)
        self.batch_d_biases.fill(0)
    
    def accumulate_gradients(self):
        self.batch_d_filters += self.d_filters
        self.batch_d_biases += self.d_biases

    def average_gradients(self, batch_size: int):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        
        self.d_filters = self.batch_d_filters / batch_size
        self.d_biases = self.batch_d_biases / batch_size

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

    def _apply_padding(self, image: np.ndarray) -> np.ndarray:
        self.input_shape = image.shape
        if self.padding == "same":
            h, w = self.input_shape
            output_h = int(np.ceil(h / self.stride))
            output_w = int(np.ceil(w / self.stride))
            pad_h = max(0, (output_h - 1) * self.stride + self.kernel_size - h)
            pad_w = max(0, (output_w - 1) * self.stride + self.kernel_size - w)
            pad_top = pad_h // 2
            pad_bottom = pad_h - pad_top
            pad_left = pad_w // 2
            pad_right = pad_w - pad_left
            return np.pad(image, ((pad_top, pad_bottom), (pad_left, pad_right)))
        elif self.padding == "valid":
            return image

    def _apply_filter(
        self,
        kernel: np.ndarray,
        bias: float,
        image: np.ndarray,
        output_h: int,
        output_w: int
    ) -> np.ndarray:
        img_h, img_w = image.shape
        output = np.zeros((output_h, output_w), dtype=float)
        h = 0
        i = 0
        while h <= img_h - self.kernel_size:
            w = 0
            j = 0
            while w <= img_w - self.kernel_size:
                region = image[h:h+self.kernel_size, w:w+self.kernel_size]
                output[i][j] = np.sum(region * kernel) + bias
                w += self.stride
                j += 1
            h += self.stride
            i += 1
        return output

    def _get_initialization_factor(self, kernel_size: int, method: str = "he") -> float:
        fan_in = kernel_size ** 2
        if method == "he":
            return np.sqrt(2.0 / fan_in)
        return 1.0

    def _initialize_params(self, num_filters: int, kernel_size: int, stride: int, padding: str):
        if isinstance(num_filters, numbers.Integral) and num_filters > 0:
            self.num_filters = num_filters
        elif "num_filters" in self.config and isinstance(self.config["num_filters"], numbers.Integral) and self.config["num_filters"] > 0:
            self.num_filters = self.config["num_filters"]
        else:
            raise ValueError("Convolutional layer num_filters config not valid")

        if isinstance(kernel_size, numbers.Integral) and kernel_size > 0:
            self.kernel_size = kernel_size
        elif "kernel_size" in self.config and isinstance(self.config["kernel_size"], numbers.Integral) and self.config["kernel_size"] > 0:
            self.kernel_size = self.config["kernel_size"]
        else:
            raise ValueError("Convolutional layer kernel_size config not valid")
        if self.kernel_size % 2 == 0:
            raise ValueError("Convolutional layer kernel_size should be odd")

        if isinstance(stride, numbers.Integral) and stride > 0:
            self.stride = stride
        elif "stride" in self.config and isinstance(self.config["stride"], numbers.Integral) and self.config["stride"] > 0:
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
