"""Shared YAML configuration loader."""
from pathlib import Path
from typing import Any, Dict
import yaml
from dotenv import load_dotenv

load_dotenv()


def load_config(path: str = "config.yaml") -> Dict[str, Any]:
    """Load project configuration from YAML."""
    with open(Path(path), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
