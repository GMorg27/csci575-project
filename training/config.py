from pathlib import Path
import json


CONFIG_PATH = Path(__file__).parent / "config.json"


class Config:
    def __init__(self):
        self.test_split: float = 0.0
        self.val_split: float = 0.0
        self.labels: list = []
        self.keywords: list = []
        self.learning_rate: float = 0.0

    def load_config(self, path: str):
        try:
            with open(path, "r", encoding="utf-8") as file:
                config = json.load(file)
                if "labels" in config:
                    self.labels = config["labels"]
                if "keywords" in config:
                    self.keywords = config["keywords"]
                if "test_split" in config:
                    self.test_split = config["test_split"]
                if "val_split" in config:
                    self.val_split = config["val_split"]
                if "learning_rate" in config:
                    self.learning_rate = config["learning_rate"]
        except Exception as e:
            print(f"Error: Cannot open file {path}; exception is {e}")

    def get_labels(self) -> list:
        return self.labels

    def get_keywords(self) -> list:
        return self.keywords

    def get_test_split(self) -> float:
        return self.test_split

    def get_val_split(self) -> float:
        return self.val_split

    def get_learning_rate(self) -> float:
        return self.learning_rate


training_config: Config = Config()
training_config.load_config(CONFIG_PATH)
