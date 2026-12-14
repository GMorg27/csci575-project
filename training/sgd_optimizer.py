import numbers

from layers.trainable_layer import TrainableLayer


class SGDOptimizer():
    def __init__(self, learning_rate: float):
        if not isinstance(learning_rate, numbers.Real) or learning_rate <= 0:
            raise ValueError("Invalid learning_rate")
        self.learning_rate: float = learning_rate

    def update(self, layers: list):
        for layer in layers:
            if not isinstance(layer, TrainableLayer):
                continue

            parameters = layer.get_parameters()
            gradients = layer.get_gradients()
            for name, param in parameters.items():
                param -= self.learning_rate * gradients[name]
