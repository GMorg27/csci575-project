from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from training.config import training_config
from layers.input_layer import InputLayer, is_image_path


class Dataset():
    def __init__(self, img_dir: str, labels: list = None, drop_suffixes: list = None, no_train_keywords: list = None):
        self.img_dir: str = img_dir
        self.labels: list = []
        self.drop_suffixes: list = []
        self.no_train_keywords: list = []
        self.label_indices: dict = {}
        self.paths: list = []
        self.path_labels: dict = {}
        self.path_subjects: list = []
        self.no_train_paths: set = set()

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

        if no_train_keywords is None:
            self.no_train_keywords = [k.lower() for k in training_config.get_no_train_keywords()]
        else:
            self.no_train_keywords = [k.lower() for k in no_train_keywords]

        self._load_paths()

    def split(
        self,
        input_layer: InputLayer,
        test_split: float = None,
        val_split: float = None,
        random_state: int = 42
    ) -> tuple:
        if test_split is None or test_split <= 0 or test_split >= 1:
            test_split = training_config.get_test_split()
        if val_split is None or val_split <= 0 or val_split >= 1:
            val_split = training_config.get_val_split()

        paths = np.array(self.paths)
        subjects = np.array(self.path_subjects)

        # Hold out test subjects
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_split, random_state=random_state)
        train_val_idx, test_idx = next(splitter.split(paths, groups=subjects))

        # Hold out validation subjects
        splitter = GroupShuffleSplit(n_splits=1, test_size=val_split, random_state=random_state)
        train_rel, val_rel = next(splitter.split(paths[train_val_idx], groups=subjects[train_val_idx]))
        train_idx = train_val_idx[train_rel]
        val_idx = train_val_idx[val_rel]

        return self._load_split(input_layer, paths, train_idx, val_idx, test_idx)

    def folds(
        self,
        input_layer: InputLayer,
        n_splits: int = None,
        val_split: float = None,
        random_state: int = 42 
    ):
        if n_splits is None:
            n_splits = training_config.get_folds()
        if val_split is None or val_split <= 0 or val_split >= 1:
            val_split = training_config.get_val_split()

        paths = np.array(self.paths)
        subjects = np.array(self.path_subjects)

        if n_splits > len(np.unique(subjects)):
            raise ValueError(f"n_splits exceeds the {len(np.unique(subjects))} subjects available")

        gkf = GroupKFold(n_splits=n_splits)
        for train_val_idx, test_idx in gkf.split(paths, groups=subjects):
            # Hold out validation subjects from this fold's training portion
            splitter = GroupShuffleSplit(n_splits=1, test_size=val_split, random_state=random_state)
            train_rel, val_rel = next(
                splitter.split(paths[train_val_idx], groups=subjects[train_val_idx])
            )
            train_idx = train_val_idx[train_rel]
            val_idx = train_val_idx[val_rel]

            yield self._load_split(input_layer, paths, train_idx, val_idx, test_idx)

    def _load_split(
        self,
        input_layer: InputLayer,
        paths: np.ndarray,
        train_idx: np.ndarray,
        val_idx: np.ndarray,
        test_idx: np.ndarray
    ) -> tuple:
        def load(idx: int, train: bool = False):
            selected = paths[idx].tolist()
            filtered = [
                path for path in selected if path not in self.no_train_paths
            ] if train else selected
            X = np.array([input_layer.forward(p) for p in filtered])
            y = self._encode_labels(filtered)
            return X, y

        X_train, y_train = load(train_idx, train=True)
        X_val, y_val = load(val_idx)
        X_test, y_test = load(test_idx)
        return X_train, y_train, X_val, y_val, X_test, y_test

    def get_paths(self) -> list:
        return self.paths

    def get_labels(self) -> list:
        return self.labels

    def _load_paths(self):
        dir_path = Path(self.img_dir)
        file_paths = [str(f) for f in dir_path.rglob("*") if f.is_file()]
        img_paths = [f for f in file_paths if is_image_path(f)]
        
        # Determine labels and subjects from file names
        self.paths = []
        self.path_labels = {}
        self.path_subjects = []
        self.no_train_paths = set()
        for path in img_paths:
            filename = Path(path).stem.lower()

            # Do not include files that end with specified substrings
            if any(filename.endswith(suffix) for suffix in self.drop_suffixes):
                continue

            # Prevent files with certain keywords from being used in training
            if any(keyword in filename for keyword in self.no_train_keywords):
                self.no_train_paths.add(path)

            for label in self.labels:
                if label in filename:
                    self.paths.append(path)
                    self.path_labels[path] = label

                    subject = filename.split("_")[0]
                    self.path_subjects.append(subject)
                    break

    def _encode_labels(self, paths: list) -> np.ndarray:
        indices = np.array([self.label_indices[self.path_labels[path]] for path in paths])
        return np.eye(len(self.labels))[indices]
