import numpy as np

from losses.loss import Loss


class CategoricalCrossEntropy(Loss):
    def __init__(self):
        self.y_true: np.ndarray = None
        self.y_pred: np.ndarray = None

    def forward(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        if y_true.shape != y_pred.shape:
            raise ValueError("y_true and y_pred must have matching shapes")

        self.y_true = y_true
        self.y_pred = np.clip(y_pred, 1e-12, 1.0) # Prevent infinite loss
        loss = -np.sum(self.y_true * np.log(self.y_pred))
        return loss / len(self.y_true) # Average loss over batch

    def backward(self) -> np.ndarray:
        if self.y_true is None or self.y_pred is None:
            raise RuntimeError("forward() must be called before backward()")

        grad = -self.y_true / self.y_pred
        return grad / len(self.y_true) # Average gradient over batch
