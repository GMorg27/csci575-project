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
        self.config: dict = layer_config.get_fully_connected_config()
        self.input_size: int = input_size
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

        self.weight_gradients: np.ndarray = np.zeros_like(self.weights)
        self.bias_gradients: np.ndarray = np.zeros_like(self.biases)
        self.batch_d_weights: np.ndarray = np.zeros_like(self.weight_gradients)
        self.batch_d_biases: np.ndarray = np.zeros_like(self.bias_gradients)

    def forward(self, inputs: np.ndarray, training: bool = True) -> np.ndarray:
        if inputs.shape != (self.input_size,):
            raise ValueError("Input shape does not match input_size")

        self.inputs = inputs
        self.output = self.inputs @ self.weights + self.biases

        # Drop random neurons during training
        if training and self.dropout > 0:
            self.dropout_mask = self.rng.random(self.num_neurons) >= self.dropout
            self.output *= self.dropout_mask
            self.output /= (1.0 - self.dropout)
        else:
            self.dropout_mask = None

        return self.output

    def backward(self, gradient: np.ndarray) -> np.ndarray:
        if gradient.shape != (self.num_neurons,):
            raise ValueError("Gradient shape does not match num_neurons")
        gradient = gradient.copy()

        if self.dropout_mask is not None:
            gradient *= self.dropout_mask
            gradient /= (1.0 - self.dropout)

        self.weight_gradients = np.outer(self.inputs, gradient)
        self.bias_gradients = gradient
        return gradient @ self.weights.T

    def get_parameters(self) -> dict:
        return {
            "weights": self.weights,
            "biases": self.biases
        }
    
    def get_gradients(self) -> dict:
        return {
            "weights": self.weight_gradients,
            "biases": self.bias_gradients
        }

    def zero_gradients(self):
        self.batch_d_weights.fill(0)
        self.batch_d_biases.fill(0)
        
    def accumulate_gradients(self):
        self.batch_d_weights += self.weight_gradients
        self.batch_d_biases += self.bias_gradients

    def average_gradients(self, batch_size: int):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        
        self.weight_gradients = self.batch_d_weights / batch_size
        self.bias_gradients = self.batch_d_biases / batch_size

    def update(self, learning_rate: float):
        self.weights -= learning_rate * self.weight_gradients
        self.biases -= learning_rate * self.bias_gradients

    def _get_initialization_factor(self, method: str = "he") -> float:
        if method == "he":
            return np.sqrt(2.0 / self.input_size)
        return 1.0

    def _initialize_params(self, num_neurons: int, dropout: float):
        if isinstance(num_neurons, numbers.Integral) and num_neurons > 0:
            self.num_neurons = num_neurons
        elif "num_neurons" in self.config and isinstance(self.config["num_neurons"], numbers.Integral) and self.config["num_neurons"] > 0:
            self.num_neurons = self.config["num_neurons"]
        else:
            raise ValueError("Fully connected layer num_neurons config not valid")

        if isinstance(dropout, numbers.Real) and 0 <= dropout < 1:
            self.dropout = dropout
        elif "dropout" in self.config and isinstance(self.config["dropout"], numbers.Real) and 0 < self.config["dropout"] < 1:
            self.dropout = self.config["dropout"]
        else:
            raise ValueError("Fully connected layer dropout config not valid")
