import numpy as np

from layers.layer import Layer


class FlatteningLayer(Layer):
    def __init__(self):
        self.input_shape: tuple = None
        self._initialize_params()

    def forward(self, X: np.ndarray, training: bool = True) -> np.ndarray:
        if X.ndim < 2:
            raise ValueError("Input must include a batch dimension and features")

        self.input_shape = X.shape
        return X.reshape(X.shape[0], -1) # Preserve batch dimension

    def backward(self, gradient: np.ndarray) -> np.ndarray:
        if self.input_shape is None:
            raise RuntimeError("forward() must be called before backward()")
        
        expected_shape = (self.input_shape[0], np.prod(self.input_shape[1:]))
        if gradient.shape != expected_shape:
            raise ValueError(
                f"Expected gradient shape {expected_shape}, got {gradient.shape}"
            )
        return gradient.reshape(self.input_shape)

    def _initialize_params(self):
        pass
    