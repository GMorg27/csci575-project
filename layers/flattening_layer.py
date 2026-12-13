import numpy as np

from layers.layer import Layer


class FlatteningLayer(Layer):
    def __init__(self):
        self.input_shape: tuple = None
        self._initialize_params()

    def forward(self, input: np.ndarray) -> np.ndarray:
        self.input_shape = input.shape
        return input.flatten()

    def backward(self, gradient: np.ndarray) -> np.ndarray:
        if self.input_shape is None:
            raise RuntimeError("forward() must be called before backward()")
        return gradient.reshape(self.input_shape)

    def _initialize_params(self):
        pass
    