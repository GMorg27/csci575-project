import sys

import numpy as np
from sklearn.metrics import accuracy_score

from layers.activation_layer import ActivationLayer
from layers.convolutional_layer import ConvolutionalLayer
from layers.flattening_layer import FlatteningLayer
from layers.fully_connected_layer import FullyConnectedLayer
from layers.pooling_layer import PoolingLayer
from layers.input_layer import InputLayer
from losses.categorical_cross_entropy import CategoricalCrossEntropy
from training.dataset import Dataset
from training.model import Model
from training.sgd_optimizer import SGDOptimizer


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m training.train <dataset_path>")
        sys.exit(1)

    input_layer = InputLayer()
    dataset = Dataset(sys.argv[1])
    print(f"Loaded {len(dataset.get_paths())} paths")
    X_train, y_train, X_val, y_val, X_test, y_test = dataset.split(input_layer)

    model = Model(
        layers=[
            # First convolutional block
            ConvolutionalLayer(1),
            ActivationLayer(activation="relu"),
            PoolingLayer(),
            # Second convolutional block
            ConvolutionalLayer(16),
            ActivationLayer(activation="relu"),
            PoolingLayer(),
            # Classification layers
            FlatteningLayer(),
            FullyConnectedLayer(4096),
            ActivationLayer(activation="relu"),
            FullyConnectedLayer(64, num_neurons=4, dropout=0),
            ActivationLayer(activation="softmax")
        ],
        loss=CategoricalCrossEntropy(),
        optimizer=SGDOptimizer()
    )

    model.train(X_train, y_train)

    train_pred = model.forward(X_train, training=False)
    train_pred_labels = np.argmax(train_pred, axis=1)
    y_train_labels = np.argmax(y_train, axis=1)
    train_accuracy = accuracy_score(y_train_labels, train_pred_labels)
    print(f"Train accuracy: {train_accuracy:.4f}")

    test_pred = model.forward(X_test, training=False)
    test_pred_labels = np.argmax(test_pred, axis=1)
    y_test_labels = np.argmax(y_test, axis=1)
    test_accuracy = accuracy_score(y_test_labels, test_pred_labels)
    print(f"Test accuracy: {test_accuracy:.4f}")

    val_pred = model.forward(X_val, training=False)
    val_pred_labels = np.argmax(val_pred, axis=1)
    y_val_labels = np.argmax(y_val, axis=1)
    val_accuracy = accuracy_score(y_val_labels, val_pred_labels)
    print(f"Validation accuracy: {val_accuracy:.4f}")
