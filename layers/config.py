from pathlib import Path
import json


CONFIG_PATH = Path(__file__).parent / "config.json"


class Config:
    def __init__(self):
        self.input: dict = {}
        self.convolutional: dict = {}
        self.activation: dict = {}
        self.pooling: dict = {}
        self.fully_connected: dict = {}

    def load_config(self, path: str):
        try:
            with open(path, "r", encoding="utf-8") as file:
                config = json.load(file)
                if "input" in config:
                    self.input = config["input"]
                if "convolutional" in config:
                    self.convolutional = config["convolutional"]
                if "activation" in config:
                    self.activation = config["activation"]
                if "pooling" in config:
                    self.pooling = config["pooling"]
                if "fully_connected" in config:
                    self.fully_connected = config["fully_connected"]
        except Exception as e:
            print(f"Error: Cannot open file {path}; exception is {e}")

    def get_input_config(self) -> dict:
        return self.input

    def get_convolutional_config(self) -> dict:
        return self.convolutional

    def get_activation_config(self) -> dict:
        return self.activation

    def get_pooling_config(self) -> dict:
        return self.pooling

    def get_fully_connected_config(self) -> dict:
        return self.fully_connected


layer_config: Config = Config()
layer_config.load_config(CONFIG_PATH)
