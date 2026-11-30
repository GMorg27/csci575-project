from pathlib import Path
import json


CONFIG_PATH = Path(__file__).parent / "config.json"


class Config:
    def __init__(self):
        self.dataset_path: str = ""
        self.test_split: float = 0.0
        self.val_split: float = 0.0
        self.labels: list = []
        self.keywords: list = []

    def load_config(self, path: str):
        try:
            with open(path, "r", encoding="utf-8") as file:
                config = json.load(file)
                if "laabels" in config:
                    self.labels = config["labels"]
                if "keywords" in config:
                    self.keywords = config["keywords"]
                if "dataset_path" in config:
                    self.test_split = config["dataset_path"]
                if "test_split" in config:
                    self.test_split = config["test_split"]
                if "val_split" in config:
                    self.val_split = config["val_split"]
        except Exception as e:
            print(f"Error: Cannot open file {path}; exception is {e}")

    def get_labels(self) -> list:
        return self.labels

    def get_keywords(self) -> list:
        return self.keywords

    def get_dataset_path(self) -> str:
        return self.dataset_path

    def get_test_split(self) -> float:
        return self.test_split

    def get_val_split(self) -> float:
        return self.val_split


training_config: Config = Config()
training_config.load_config(CONFIG_PATH)
