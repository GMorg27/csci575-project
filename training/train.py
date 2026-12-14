import sys

from matplotlib import pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from layers.activation_layer import ActivationLayer
from layers.convolutional_layer import ConvolutionalLayer
from layers.flattening_layer import FlatteningLayer
from layers.fully_connected_layer import FullyConnectedLayer
from layers.pooling_layer import PoolingLayer
from layers.input_layer import InputLayer
from losses.categorical_cross_entropy import CategoricalCrossEntropy
from training.config import training_config
from training.dataset import Dataset
from training.model import Model
from training.sgd_optimizer import SGDOptimizer


SPLITS = ("train", "val", "test")
METRIC_KEYS = ("acc", "precision", "recall", "f1")


def build_model(learning_rate: float) -> Model:
    return Model(
        layers=[
            # First convolutional block
            ConvolutionalLayer(1),
            ActivationLayer(activation="relu"),
            PoolingLayer(),
            # Second convolutional block
            ConvolutionalLayer(16),
            ActivationLayer(activation="relu"),
            PoolingLayer(),
            # Third convolutional block
            ConvolutionalLayer(16),
            ActivationLayer(activation="relu"),
            PoolingLayer(),
            # Classification layers
            FlatteningLayer(),
            FullyConnectedLayer(2048),
            ActivationLayer(activation="relu"),
            FullyConnectedLayer(64, num_neurons=4, dropout=0),
            ActivationLayer(activation="softmax")
        ],
        loss=CategoricalCrossEntropy(),
        optimizer=SGDOptimizer(learning_rate)
    )

def predict_labels(model: Model, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    pred = model.forward(X, training=False)
    return np.argmax(y, axis=1), np.argmax(pred, axis=1)

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> dict:
    labels = range(n_classes)
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    return {
        "acc": accuracy_score(y_true, y_pred),
        "precision": p.mean(),
        "recall": r.mean(),
        "f1": f.mean(),
        "per_class": np.stack([p, r, f]),
    }

def report_metrics(name: str, fold_metrics: list, class_names: list):
    print(f"\n=== {name} (mean ± std over {len(fold_metrics)} folds) ===")
    for key in METRIC_KEYS:
        vals = np.array([m[key] for m in fold_metrics])
        print(f"{key:>10}: {vals.mean():.4f} ± {vals.std():.4f}")

    per_class = np.stack([m["per_class"] for m in fold_metrics])
    mean, std = per_class.mean(axis=0), per_class.std(axis=0)
    print(f"\n{'class':>15} {'precision':>16} {'recall':>16} {'f1':>16}")
    for i, cname in enumerate(class_names):
        cells = [f"{mean[j, i]:.4f} ± {std[j, i]:.4f}" for j in range(3)]
        print(f"{cname:>15} {cells[0]:>16} {cells[1]:>16} {cells[2]:>16}")

def plot_confusion_matrix(name: str, cm: np.ndarray, class_names: list):
    # Normalize confusion matrix by row
    cm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format=".2f"
    )
    ax.set_title(f"Normalized Confusion Matrix - {name}")
    fig.tight_layout()
    plt.show()
    plt.close(fig)

def plot_metrics_by_epoch(histories: list, learning_rate: float):
    plots = [("acc", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1-Score")]

    def mean(key: str) -> np.ndarray:
        runs = [h[key] for h in histories]
        n = min(len(r) for r in runs)
        arr = np.array([r[:n] for r in runs])
        return arr.mean(axis=0)

    for key, label in plots:
        fig, ax = plt.subplots()
        for split, color, name in (("train", "red", "train"), ("val", "blue", "validation")):
            result = mean(f"{split}_{key}")
            epochs = np.arange(1, len(result) + 1)
            ax.plot(epochs, result, label=name, color=color)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.set_title(f"{label} vs. Epoch (learning_rate={learning_rate})")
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

    class_names = dataset.get_labels()
    n_classes = len(class_names)

    fold_metrics = {s: [] for s in SPLITS}
    summed_cms = {s: np.zeros((n_classes, n_classes), dtype=int) for s in SPLITS}
    histories = []

    epochs = training_config.get_epochs()
    learning_rate = training_config.get_learning_rate()
    batch_size = training_config.get_batch_size()

    for fold, (X_train, y_train, X_val, y_val, X_test, y_test) in enumerate(
        dataset.folds(input_layer), start=1
    ):
        print(f"\n=== Fold {fold} ===")

        # Use a fresh model each fold so weights don't leak between folds
        model = build_model(learning_rate)

        # Train the model and store its metrics at each epoch
        history = model.train(X_train, y_train, epochs, batch_size, X_val=X_val, y_val=y_val)
        histories.append(history)

        for split, (X, y) in zip(SPLITS, [(X_train, y_train), (X_val, y_val), (X_test, y_test)]):
            y_true, y_pred = predict_labels(model, X, y)
            fold_metrics[split].append(compute_metrics(y_true, y_pred, n_classes))
            summed_cms[split] += confusion_matrix(y_true, y_pred, labels=range(n_classes))

    # Report metrics
    for split in SPLITS:
        report_metrics(split.capitalize(), fold_metrics[split], class_names)
    for split in SPLITS:
        plot_confusion_matrix(split.capitalize(), summed_cms[split], class_names)
    plot_metrics_by_epoch(histories, learning_rate)
