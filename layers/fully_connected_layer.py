import numbers

import numpy as np
from numpy.random import Generator

from layers.config import layer_config
from layers.trainable_layer import TrainableLayer


class FullyConnectedLayer(TrainableLayer):
    def __init__(
        self,
        input_size: int,
        num_neurons: int = None,
        dropout: float = None,
        random_state: int = 42
    ):
        if not isinstance(input_size, int) or input_size <= 0:
            raise ValueError("input_size must be a positive integer")
        self.input_size: int = input_size

        self.config: dict = layer_config.get_fully_connected_config()
        self.num_neurons: int = 0
        self.dropout: float = 0.0

        self.inputs: np.ndarray = None
        self.output: np.ndarray = None
        self.dropout_mask: np.ndarray = None

        self._initialize_params(num_neurons, dropout)

        self.rng: Generator = np.random.default_rng(seed=random_state)
        self.weights: np.ndarray = self.rng.standard_normal(
            (self.input_size, self.num_neurons)
        ) * self._get_initialization_factor()
        self.biases: np.ndarray = np.zeros(self.num_neurons)

        self.d_weights: np.ndarray = np.zeros_like(self.weights)
        self.d_biases: np.ndarray = np.zeros_like(self.biases)

    def forward(self, X: np.ndarray, training: bool = True) -> np.ndarray:
        if X.ndim != 2 or X.shape[1] != self.input_size:
            raise ValueError(f"Expected input shape (batch_size, {self.input_size})")

        self.inputs = X
        self.output = X @ self.weights + self.biases

        # Drop random neurons during training
        if training and self.dropout > 0:
            self.dropout_mask = self.rng.random(self.output.shape) >= self.dropout
            self.output *= self.dropout_mask
            self.output /= (1.0 - self.dropout)
        else:
            self.dropout_mask = None

        return self.output

    def backward(self, gradient: np.ndarray) -> np.ndarray:
        if self.inputs is None:
            raise RuntimeError("forward() must be called before backward()")

        expected_shape = (self.inputs.shape[0], self.num_neurons)
        if gradient.shape != expected_shape:
            raise ValueError(f"Expected gradient shape {expected_shape}, got {gradient.shape}")
        gradient = gradient.copy()

        if self.dropout_mask is not None:
            gradient *= self.dropout_mask
            gradient /= (1.0 - self.dropout)

        self.d_weights = self.inputs.T @ gradient
        self.d_biases = np.sum(gradient, axis=0)
        return gradient @ self.weights.T

    def get_parameters(self) -> dict:
        return {
            "weights": self.weights,
            "biases": self.biases
        }
    
    def get_gradients(self) -> dict:
        return {
            "weights": self.d_weights,
            "biases": self.d_biases
        }

    def _get_initialization_factor(self, method: str = "he") -> float:
        if method == "he":
            return np.sqrt(2.0 / self.input_size)
        return 1.0

    def _initialize_params(self, num_neurons: int, dropout: float):
        if isinstance(num_neurons, int) and num_neurons > 0:
            self.num_neurons = num_neurons
        elif "num_neurons" in self.config and isinstance(self.config["num_neurons"], int) and self.config["num_neurons"] > 0:
            self.num_neurons = self.config["num_neurons"]
        else:
            raise ValueError("Fully connected layer num_neurons config not valid")

        if isinstance(dropout, numbers.Real) and 0 <= dropout < 1:
            self.dropout = dropout
        elif "dropout" in self.config and isinstance(self.config["dropout"], numbers.Real) and 0 <= self.config["dropout"] < 1:
            self.dropout = self.config["dropout"]
        else:
            raise ValueError("Fully connected layer dropout config not valid")
