import numpy as np

from layers.layer import Layer


class Model():
    def __init__(self, layers: list = None):
        self.layers: list = layers or []

    def add_layer(self, layer: Layer):
        self.layers.append(layer)

    def forward(self, x: np.ndarray) -> np.ndarray:
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, gradient: np.ndarray) -> np.ndarray:
        for layer in reversed(self.layers):
            gradient = layer.backward(gradient)
        return gradient
        