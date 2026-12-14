import matplotlib.pyplot as plt
import sys

import numpy as np

from layers.activation_layer import ActivationLayer
from layers.flattening_layer import FlatteningLayer
from layers.fully_connected_layer import FullyConnectedLayer
from layers.input_layer import InputLayer
from layers.convolutional_layer import ConvolutionalLayer
from layers.pooling_layer import PoolingLayer


def visualize(image: np.ndarray, title: str):
    plt.figure(title)
    plt.imshow(image, cmap="gray")
    plt.axis("off")
    plt.show()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m tests.layers_test <image_path>")
        sys.exit(1)

    path = sys.argv[1]
    input_layer = InputLayer(width=64, height=64)
    input_output = input_layer.forward(path)
    visualize(input_output[0], "Input layer")

    batch_input = np.expand_dims(input_output, axis=0)

    # Horizontal edge detection kernel
    kernel = np.array([
        [-1, -2, -1],
        [ 0,  0,  0],
        [ 1,  2,  1]
    ])
    convolutional_layer = ConvolutionalLayer(
        1,
        num_filters=16,
        kernel_size=3,
        stride=1,
        padding="same",
        random_state=42,
        default_kernel=kernel
    )
    convolutional_output = convolutional_layer.forward(batch_input)
    visualize(convolutional_output[0, 0], "Convolutional layer (horizontal edge detection)")

    # Vertical edge detection kernel
    kernel = np.array([
        [-1,  0,  1],
        [-2,  0,  2],
        [-1,  0,  1]
    ])
    convolutional_layer = ConvolutionalLayer(
        1,
        num_filters=1,
        kernel_size=3,
        stride=1,
        padding="same",
        random_state=42,
        default_kernel=kernel
    )
    convolutional_output = convolutional_layer.forward(batch_input)
    visualize(convolutional_output[0, 0], "Convolutional layer (vertical edge detection)")

    activation_layer = ActivationLayer(activation="tanh")
    activation_output = activation_layer.forward(convolutional_output)
    visualize(activation_output[0, 0], "Activation layer (ReLU)")

    pooling_layer = PoolingLayer()
    pooling_output = pooling_layer.forward(activation_output)
    visualize(pooling_output[0, 0], "Pooling layer")

    flattening_layer = FlatteningLayer()
    flattening_output = flattening_layer.forward(pooling_output)
    print("Flattened shape", flattening_output.shape)

    fully_connected_layer = FullyConnectedLayer(flattening_output.shape[1])
    fully_connected_output = fully_connected_layer.forward(flattening_output)
    print("Fully connected layer shape", fully_connected_output.shape)
