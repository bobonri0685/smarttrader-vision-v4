from dataclasses import dataclass, asdict
from typing import Optional, Tuple
import json
import os

CONFIG_FILE = "config.json"


@dataclass
class CaptureConfig:
    monitor: int = 1
    # region = (left, top, width, height)
    region: Optional[Tuple[int, int, int, int]] = None
    interval_seconds: float = 1.0


@dataclass
class AppConfig:
    capture: CaptureConfig


# Config padrão em memória
capture_config = CaptureConfig()
app_config = AppConfig(capture=capture_config)


def save_config():
    """Salva configurações em config.json na raiz do projeto."""
    data = {
        "capture": asdict(app_config.capture),
    }
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)


def load_config():
    """Carrega configurações de config.json, se existir."""
    global capture_config, app_config

    if not os.path.exists(CONFIG_FILE):
        return

    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    cap = data.get("capture", {})
    capture_config.monitor = cap.get("monitor", capture_config.monitor)
    region = cap.get("region", None)
    if region is not None:
        # garantir que seja tupla
        capture_config.region = tuple(region)
    capture_config.interval_seconds = cap.get(
        "interval_seconds", capture_config.interval_seconds
    )

    app_config.capture = capture_config