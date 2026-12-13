from layers.trainable_layer import TrainableLayer
from training.config import training_config


class SGDOptimizer():
    def __init__(self, learning_rate: float = None):
        self.learning_rate: float = 0.0
        if learning_rate is None:
            self.learning_rate = training_config.get_learning_rate()
        else:
            self.learning_rate = learning_rate

    def update(self, layers: list):
        for layer in layers:
            if not isinstance(layer, TrainableLayer):
                continue

            parameters = layer.get_parameters()
            gradients = layer.get_gradients()
            for name, param in parameters.items():
                param -= self.learning_rate * gradients[name]
