import numpy as np

from layers.config import layer_config


SUPPORTED_ACTIVATIONS = ("relu", "leaky_relu", "tanh")


class ActivationLayer():
    def __init__(self, activation: str = None, alpha: float = None):
        self.config: dict = layer_config.get_activation_config()
        self.activation: str = ""
        self.alpha: float = 0.0
        self.inputs: np.ndarray = None

        self._initialize_params(activation, alpha)

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        self.inputs = inputs
        if self.activation == "relu":
            return np.maximum(0, inputs)
        elif self.activation == "leaky_relu":
            return np.where(inputs > 0, inputs, self.alpha * inputs)
        elif self.activation == "tanh":
            return np.tanh(inputs)

    def backward(self, gradient: np.ndarray) -> np.ndarray:
        if self.inputs is None:
            raise RuntimeError("forward() must be called before backward()")

        if gradient.shape != self.inputs.shape:
            raise ValueError("gradient shape must match input shape")

        derivative = 1.0
        if self.activation == "relu":
            derivative = (self.inputs > 0).astype(float)
        elif self.activation == "leaky_relu":
            derivative = np.where(self.inputs > 0, 1.0, self.alpha)
        else:
            tanh = np.tanh(self.inputs)
            derivative = 1 - tanh ** 2
        return gradient * derivative

    def _initialize_params(self, activation: str, alpha: float):
        if isinstance(activation, str) and activation != "":
            self.activation = activation.lower()
        elif "activation" in self.config and isinstance(self.config["activation"], str) and self.config["activation"] != "":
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
