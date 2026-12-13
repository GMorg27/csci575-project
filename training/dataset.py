from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from training.config import training_config
from layers.input_layer import InputLayer, is_image_path


class Dataset():
    def __init__(self, img_dir: str, labels: list = None, drop_suffixes: list = None, keywords: list = None):
        self.img_dir: str = img_dir
        self.labels: list = []
        self.drop_suffixes: list = []
        self.label_indices: dict = {}
        self.keywords: list = []
        self.paths: list = []
        self.path_labels: dict = {}
        self.path_strata: list = []

        if labels is None:
            self.labels = [l.lower() for l in training_config.get_labels()]
        else:
            self.labels = [l.lower() for l in labels]
        self.label_indices = {
            label: i for i, label in enumerate(self.labels)
        }

        if drop_suffixes is None:
            self.drop_suffixes = [s.lower() for s in training_config.get_drop_suffixes()]
        else:
            self.drop_suffixes = [s.lower() for s in drop_suffixes]

        if keywords is None:
            self.keywords = [k.lower() for k in training_config.get_keywords()]
        else:
            self.keywords = [k.lower() for k in keywords]

        self._load_paths()

    def split(
        self,
        input_layer: InputLayer,
        test_split: float = None,
        val_split: float = None,
        stratify: bool = True,
        random_state: int = 42
    ) -> tuple:
        if test_split is None or test_split <= 0 or test_split >= 1:
            test_split = training_config.get_test_split()
        if val_split is None or val_split <= 0 or val_split >= 1:
            val_split = training_config.get_val_split()

        # Split path list into train, test, and validation lists
        train_val_paths, test_paths, train_val_strata, test_strata = train_test_split(
            self.paths,
            self.path_strata,
            test_size=test_split,
            stratify=self.path_strata if stratify else None,
            random_state=random_state
        )
        train_paths, val_paths = train_test_split(
            train_val_paths,
            test_size=val_split,
            stratify=train_val_strata if stratify else None,
            random_state=random_state
        )

        # Process each image through input layer
        X_train = np.array([input_layer.forward(path) for path in train_paths])
        X_val = np.array([input_layer.forward(path) for path in val_paths])
        X_test = np.array([input_layer.forward(path) for path in test_paths])
        y_train = self._encode_labels(train_paths)
        y_val = self._encode_labels(val_paths)
        y_test = self._encode_labels(test_paths)

        return X_train, y_train, X_val, y_val, X_test, y_test

    def get_paths(self) -> list:
        return self.paths

    def _load_paths(self):
        dir_path = Path(self.img_dir)
        file_paths = [str(f) for f in dir_path.rglob("*") if f.is_file()]
        img_paths = [f for f in file_paths if is_image_path(f)]
        
        # Determine labels and keywords from file names
        self.paths = []
        self.path_labels = {}
        self.path_strata = []
        for path in img_paths:
            filename = Path(path).stem.lower()

            # Do not include files that end with specified substrings
            include = True
            for suffix in self.drop_suffixes:
                if filename.endswith(suffix):
                    include = False
                    break
            if not include:
                continue

            strata = ""
            for label in self.labels:
                if label in filename:
                    self.paths.append(path)
                    self.path_labels[path] = label
                    strata += label

                    for kwrd in self.keywords:
                        if kwrd in filename:
                            strata += f"_{kwrd}"
                    self.path_strata.append(strata)
                    break

    def _encode_labels(self, paths: list) -> np.ndarray:
        indices = np.array([self.label_indices[self.path_labels[path]] for path in paths])
        return np.eye(len(self.labels))[indices]
