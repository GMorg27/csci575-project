import numpy as np

from layers.layer import Layer
from layers.trainable_layer import TrainableLayer
from losses.loss import Loss
from training.config import training_config
from training.sgd_optimizer import SGDOptimizer


class Model():
    def __init__(self, layers: list = None, loss: Loss = None, optimizer: SGDOptimizer = None):
        self.layers: list = layers or []
        self.loss: Loss = loss
        self.optimizer: SGDOptimizer = optimizer

    def add_layer(self, layer: Layer):
        self.layers.append(layer)

    def set_loss(self, loss: Loss):
        self.loss = loss

    def set_optimizer(self, optimizer: SGDOptimizer):
        self.optimizer = optimizer

    def forward(self, X: np.ndarray, training: bool = True) -> np.ndarray:
        for layer in self.layers:
            X = layer.forward(X, training)
        return X

    def backward(self, gradient: np.ndarray) -> np.ndarray:
        for layer in reversed(self.layers):
            gradient = layer.backward(gradient)
        return gradient

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        epochs: int = None,
        batch_size: int = None
    ):
        if self.loss is None or self.optimizer is None:
            raise ValueError("Loss function and optimizer required")
        
        if epochs is None:
            epochs = training_config.get_epochs()
        if not isinstance(epochs, int) or epochs <= 0:
            raise ValueError("epochs must be a positive integer")
        
        if batch_size is None:
            batch_size = training_config.get_batch_size()
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")

        if X_train.shape[0] != y_train.shape[0]:
            raise ValueError("X_train and y_train lengths must match")

        num_samples = X_train.shape[0]
        for epoch in range(epochs):
            # Shuffle training data
            indices = np.random.permutation(num_samples)
            X_shuffled = X_train[indices]
            y_shuffled = y_train[indices]

            epoch_loss = 0.0
            num_batches = 0
            for i in range(0, num_samples, batch_size):
                X_batch = X_shuffled[i:i+batch_size]
                y_batch = y_shuffled[i:i+batch_size]
                batch_loss = self._train_step(X_batch, y_batch)
                epoch_loss += batch_loss * X_batch.shape[0]
                num_batches += 1
                print(f"Batch {num_batches} - Loss: {batch_loss:.4f}")

            epoch_loss /= num_samples
            print(f"Epoch {epoch + 1}/{epochs} - Loss: {epoch_loss:.4f}")

    def _train_step(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        y_pred = self.forward(X)
        batch_loss = self.loss.forward(y, y_pred)
        gradient = self.loss.backward()
        self.backward(gradient)
        self.optimizer.update(self.layers)
        return batch_loss

    def _zero_gradients(self):
        for layer in self.layers:
            if isinstance(layer, TrainableLayer):
                layer.zero_gradients()

    def _accumulate_gradients(self):
        for layer in self.layers:
            if isinstance(layer, TrainableLayer):
                layer.accumulate_gradients()

    def _average_gradients(self, batch_size: int):
        for layer in self.layers:
            if isinstance(layer, TrainableLayer):
                layer.average_gradients(batch_size)
    