import sys

from layers.input_layer import InputLayer
from training.dataset import Dataset


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m tests.dataset_test <dataset_path>")
        sys.exit(1)

    input_layer = InputLayer(width=64, height=64)
    dataset = Dataset(sys.argv[1])

    print(f"{len(dataset.get_paths())} paths")

    X_train, y_train, X_val, y_val, X_test, y_test = dataset.split(input_layer)

    print("X_train.shape", X_train.shape)
    print("X_train[0]", X_train[0])
    print("y_train.shape", y_train.shape)
    print("y_train[0]", y_train[0])
    print("X_val.shape", X_val.shape)
    print("X_val[0]", X_val[0])
    print("y_val.shape", y_val.shape)
    print("y_val[0]", y_val[0])
    print("X_test.shape", X_test.shape)
    print("X_test[0]", X_test[0])
    print("y_test.shape", y_test.shape)
    print("y_test[0]", y_test[0])
    