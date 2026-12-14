import sys

from matplotlib import pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix, precision_recall_fscore_support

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


def report_metrics(name: str, y_true: np.ndarray, y_pred: np.ndarray, class_names: list):
    print(f"\n=== {name} ===")
    print(classification_report(
        y_true, y_pred,
        labels=range(len(class_names)),
        target_names=class_names,
        digits=4,
        zero_division=0,
    ))

def plot_confusion_matrix(name: str, y_true: np.ndarray, y_pred: np.ndarray, class_names: list):
    labels = range(len(class_names))
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(
        confusion_matrix(y_true, y_pred, labels=labels),
        display_labels=class_names,
    ).plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(f"Confusion Matrix - {name}")
    fig.tight_layout()
    plt.show()
    plt.close(fig)

def plot_metrics_by_epoch(metrics: dict):
    epochs = np.arange(1, len(metrics["train_acc"]) + 1)

    plots = [
        ("acc", "Accuracy"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1-Score"),
    ]
    for key, label in plots:
        fig, ax = plt.subplots()
        ax.plot(epochs, metrics[f"train_{key}"], label="train", color="red")
        if len(metrics[f"val_{key}"]) > 0:
            ax.plot(epochs, metrics[f"val_{key}"], label="validation", color="blue")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.set_title(f"{label} vs. Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
        plt.show()
        plt.close(fig)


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

    metrics = model.train(X_train, y_train, X_val=X_val, y_val=y_val)

    # Report metrics
    class_names = dataset.get_labels()

    train_pred = model.forward(X_train, training=False)
    train_pred_labels = np.argmax(train_pred, axis=1)
    y_train_labels = np.argmax(y_train, axis=1)
    
    val_pred = model.forward(X_val, training=False)
    val_pred_labels = np.argmax(val_pred, axis=1)
    y_val_labels = np.argmax(y_val, axis=1)

    test_pred = model.forward(X_test, training=False)
    test_pred_labels = np.argmax(test_pred, axis=1)
    y_test_labels = np.argmax(y_test, axis=1)

    report_metrics("Train", y_train_labels, train_pred_labels, class_names)
    report_metrics("Validation", y_val_labels, val_pred_labels, class_names)
    report_metrics("Test", y_test_labels, test_pred_labels, class_names)

    plot_confusion_matrix("Train", y_train_labels, train_pred_labels, class_names)
    plot_confusion_matrix("Validation", y_val_labels, val_pred_labels, class_names)
    plot_confusion_matrix("Test", y_test_labels, test_pred_labels, class_names)

    plot_metrics_by_epoch(metrics)
