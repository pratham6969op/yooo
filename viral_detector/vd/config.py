"""Config loading and small helpers."""
import re
from pathlib import Path

import yaml


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_channel(text: str) -> str:
    """Accept 'https://www.twitch.tv/name', 'twitch.tv/name', '#name' or 'name'."""
    text = text.strip()
    m = re.search(r"twitch\.tv/([A-Za-z0-9_]+)", text)
    return (m.group(1) if m else text.lstrip("#@")).lower()


def data_path(cfg: dict, key: str) -> Path:
    p = Path(cfg["paths"]["data_dir"])
    p.mkdir(parents=True, exist_ok=True)
    return p / cfg["paths"][key]
