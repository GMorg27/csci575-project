import numpy as np

from layers.config import layer_config
from layers.layer import Layer


SUPPORTED_ACTIVATIONS = ("relu", "leaky_relu", "tanh", "softmax")


class ActivationLayer(Layer):
    def __init__(self, activation: str = None, alpha: float = None):
        self.config: dict = layer_config.get_activation_config()
        self.activation: str = ""
        self.alpha: float = 0.0
        self.inputs: np.ndarray = None
        self.outputs: np.ndarray = None

        self._initialize_params(activation, alpha)

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        self.inputs = inputs
        if self.activation == "relu":
            self.outputs = np.maximum(0, inputs)
        elif self.activation == "leaky_relu":
            self.outputs = np.where(inputs > 0, inputs, self.alpha * inputs)
        elif self.activation == "tanh":
            self.outputs = np.tanh(inputs)
        elif self.activation == "softmax":
            shifted = inputs - np.max(inputs, axis=-1, keepdims=True) # Subtract maximum for numerical stability
            e_x = np.exp(shifted)
            self.outputs = e_x / np.sum(e_x, axis=-1, keepdims=True)

        return self.outputs

    def backward(self, gradient: np.ndarray) -> np.ndarray:
        if self.inputs is None or self.outputs is None:
            raise RuntimeError("forward() must be called before backward()")

        if gradient.shape != self.inputs.shape:
            raise ValueError("Gradient shape must match input shape")

        derivative = 1.0
        if self.activation == "relu":
            derivative = (self.inputs > 0).astype(float)
        elif self.activation == "leaky_relu":
            derivative = np.where(self.inputs > 0, 1.0, self.alpha)
        elif self.activation == "tanh":
            derivative = 1 - self.outputs ** 2
        elif self.activation == "softmax":
            dot = np.sum(gradient * self.outputs, axis=-1, keepdims=True)
            return self.outputs * (gradient - dot)

        return gradient * derivative

    def _initialize_params(self, activation: str, alpha: float):
        if isinstance(activation, str) and activation:
            self.activation = activation.lower()
        elif "activation" in self.config and isinstance(self.config["activation"], str):
            self.activation = self.config["activation"].lower()
        else:
            raise ValueError("Activation layer activation config not valid")
        if self.activation not in SUPPORTED_ACTIVATIONS:
            raise ValueError(f"Activation function {self.activation} not supported")

        if isinstance(alpha, float) and alpha > 0:
            self.alpha = alpha
        elif "alpha" in self.config and isinstance(self.config["alpha"], float) and self.config["alpha"] > 0:
            self.alpha = self.config["alpha"]
        else:
            raise ValueError("Activation layer alpha config not valid")
