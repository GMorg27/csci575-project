from abc import abstractmethod

from layers.layer import Layer


class TrainableLayer(Layer):
    @abstractmethod
    def get_parameters(self) -> dict:
        pass

    @abstractmethod
    def get_gradients(self) -> dict:
        pass

    @abstractmethod
    def zero_gradients(self):
        pass

    @abstractmethod
    def accumulate_gradients(self):
        pass

    @abstractmethod
    def average_gradients(self, batch_size: int):
        pass
    