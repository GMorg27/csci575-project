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

    def forward(self, X: np.ndarray) -> np.ndarray:
        # Single image
        if X.ndim == 2:
            for layer in self.layers:
                X = layer.forward(X)
            return X

        # Batch of images
        outputs = []
        for image in X:
            output = image
            for layer in self.layers:
                output = layer.forward(output)
            outputs.append(output)
        return np.array(outputs)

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
        if epochs is None:
            epochs = training_config.get_epochs()
        if epochs <= 0:
            raise ValueError("epochs not valid")
        
        if batch_size is None:
            batch_size = training_config.get_batch_size()
        if batch_size <= 0:
            raise ValueError("batch_size not valid")

        num_samples = X_train.shape[0]
        for epoch in range(epochs):
            # Shuffle training data
            indices = np.random.permutation(num_samples)
            X_train = X_train[indices]
            y_train = y_train[indices]

            epoch_loss = 0.0
            num_batches = 0
            for i in range(0, num_samples, batch_size):
                X_batch = X_train[i:i+batch_size]
                y_batch = y_train[i:i+batch_size]
                batch_loss = self._train_step(X_batch, y_batch)
                epoch_loss += batch_loss
                num_batches += 1
                print(f"Batch {num_batches} - Loss: {batch_loss:.4f}")

            epoch_loss /= num_batches
            print(f"Epoch {epoch + 1}/{epochs} - Loss: {epoch_loss:.4f}")

    def _train_step(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        if self.loss is None or self.optimizer is None:
            raise ValueError("Loss function and optimizer required")

        self._zero_gradients()
        batch_size = X.shape[0]
        batch_loss = 0.0

        for image, label in zip(X, y):
            y_pred = self.forward(image)
            batch_loss += self.loss.forward(label, y_pred)
            gradient = self.loss.backward()
            self.backward(gradient)
            self._accumulate_gradients()

        self._average_gradients(batch_size)
        self.optimizer.update(self.layers)
        
        return batch_loss / batch_size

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
    