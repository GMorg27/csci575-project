import numpy as np

from layers.layer import Layer
from losses.loss import Loss


class Model():
    def __init__(self, layers: list = None, loss: Loss = None):
        self.layers: list = layers or []
        self.loss: Loss = loss

    def add_layer(self, layer: Layer):
        self.layers.append(layer)

    def set_loss(self, loss: Loss):
        self.loss = loss

    def forward(self, X: np.ndarray) -> np.ndarray:
        for layer in self.layers:
            X = layer.forward(X)
        return X

    def backward(self, gradient: np.ndarray) -> np.ndarray:
        for layer in reversed(self.layers):
            gradient = layer.backward(gradient)
        return gradient

    def train_step(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        pred = self.forward(X)
        loss = self.loss.forward(y)
        
        gradient = self.loss.backward()
        self.backward(gradient)
        
        return loss