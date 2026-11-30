from pathlib import Path
import json


CONFIG_PATH = Path(__file__).parent / "config.json"


class Config:
    def __init__(self):
        self.input: dict = {}
        self.convolutional: dict = {}

    def load_config(self, path: str):
        try:
            with open(path, "r", encoding="utf-8") as file:
                config = json.load(file)
                if "input" in config:
                    self.input = config["input"]
                if "convolutional" in config:
                    self.convolutional = config["convolutional"]
        except Exception as e:
            print(f"Error: Cannot open file {path}; exception is {e}")

    def get_input_config(self) -> dict:
        return self.input

    def get_convolutional_config(self) -> dict:
        return self.convolutional


layer_config: Config = Config()
layer_config.load_config(CONFIG_PATH)
