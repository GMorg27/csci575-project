import numpy as np
from sklearn.metrics import precision_recall_fscore_support

from layers.layer import Layer
from layers.trainable_layer import TrainableLayer
from losses.loss import Loss
from training.config import training_config
from training.sgd_optimizer import SGDOptimizer


class Model():
    def __init__(
        self,
        layers: list = None,
        loss: Loss = None,
        optimizer: SGDOptimizer = None,
        random_state: int = 42
    ):
        self.rng = np.random.default_rng(random_state)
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
        batch_size: int = None,
        X_val: np.ndarray = None,
        y_val: np.ndarray = None
    ) -> dict:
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

        metrics = {
            "train_acc": [],
            "train_precision": [],
            "train_recall": [],
            "train_f1": [],
            "val_acc": [],
            "val_precision": [],
            "val_recall": [],
            "val_f1": []
        }

        num_samples = X_train.shape[0]
        for epoch in range(epochs):
            # Shuffle training data
            indices = self.rng.permutation(num_samples)
            X_shuffled = X_train[indices]
            y_shuffled = y_train[indices]

            epoch_loss = 0.0
            epoch_true, epoch_pred = [], []
            for i in range(0, num_samples, batch_size):
                X_batch = X_shuffled[i:i+batch_size]
                y_batch = y_shuffled[i:i+batch_size]
                y_pred, batch_loss = self._train_step(X_batch, y_batch)
                epoch_loss += batch_loss * X_batch.shape[0]
                epoch_true.append(y_batch.argmax(axis=1))
                epoch_pred.append(y_pred.argmax(axis=1))

            # Compute training metrics
            y_true, y_hat = np.concatenate(epoch_true), np.concatenate(epoch_pred)
            p, r, f1, _ = precision_recall_fscore_support(
                y_true, y_hat, average="macro", zero_division=0
            )
            metrics["train_acc"].append((y_true == y_hat).mean())
            metrics["train_precision"].append(p)
            metrics["train_recall"].append(r)
            metrics["train_f1"].append(f1)

            # Compute validation metrics
            if X_val is not None and y_val is not None:
                val_prob = self.forward(X_val, training=False)
                y_true, y_hat = y_val.argmax(axis=1), val_prob.argmax(axis=1)
                p, r, f1, _ = precision_recall_fscore_support(
                    y_true, y_hat, average="macro", zero_division=0
                )
                metrics["val_acc"].append((y_true == y_hat).mean())
                metrics["val_precision"].append(p)
                metrics["val_recall"].append(r)
                metrics["val_f1"].append(f1)

            epoch_loss /= num_samples
            print(f"Epoch {epoch + 1}/{epochs} - Loss: {epoch_loss:.4f}")

        return metrics

    def _train_step(self, X: np.ndarray, y: np.ndarray) -> tuple:
        y_pred = self.forward(X)
        batch_loss = self.loss.forward(y, y_pred)
        gradient = self.loss.backward()
        self.backward(gradient)
        self.optimizer.update(self.layers)
        return y_pred, batch_loss
    