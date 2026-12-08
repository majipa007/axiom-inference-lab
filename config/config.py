import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


class Config:
    def __init__(self):
        self.model_repo: str = "Majipa/axiom"
        self.model_dir: Path = Path(".local/model")
        self.model_path: Path = self.model_dir / "model.safetensors"
        self.device: str = os.getenv("device")
