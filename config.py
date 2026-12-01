"""Settings shared by preprocessing, training and the two prediction commands."""

import json
import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).with_name("config.txt")


def read_class_names(path):
    """Read the actual model output order from a Keras-style name -> index map."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Class mapping missing: {path}. Supply the mapping saved with this model.")
    mapping = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(mapping, dict) or len(mapping) < 2:
        raise ValueError(f"{path}: expected a JSON object mapping class names to indices.")
    if any(not name.strip() or type(i) is not int for name, i in mapping.items()):
        raise ValueError(f"{path}: class names must be nonempty and indices must be integers.")
    if sorted(mapping.values()) != list(range(len(mapping))):
        raise ValueError(f"{path}: class indices must be unique and contiguous from zero.")
    return tuple(sorted(mapping, key=mapping.get))


@dataclass(frozen=True)
class Settings:
    raw_dir: Path
    processed_dir: Path
    runs_dir: Path
    depth_weights: Path
    depth_encoder: str
    class_names: tuple[str, ...]
    image_size: tuple[int, int]
    backbone: str
    optimizer: str
    learning_rate: float
    epochs: int
    batch_size: int
    val_split: float
    seed: int


def load_config(path=None):
    """Relative paths in a settings file are anchored to that file."""
    path = Path(path or os.environ.get("BUNDESLIGA_CONFIG", DEFAULT_CONFIG)).expanduser().resolve()
    values = {}
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        key = key.strip()
        if not sep or not value.strip() or key in values:
            raise ValueError(f"{path}:{number}: expected a unique KEY=value.")
        values[key] = value.strip()
    expected = set("RAW_DIR PROCESSED_DIR RUNS_DIR DEPTH_WEIGHTS DEPTH_ENCODER CLASS_MAP IMAGE_SIZE BACKBONE OPTIMIZER LEARNING_RATE EPOCHS BATCH_SIZE VAL_SPLIT SEED".split())
    if values.keys() != expected:
        raise ValueError(f"{path}: missing keys {sorted(expected - values.keys())}, unknown keys {sorted(values.keys() - expected)}")

    def location(key):
        return (path.parent / Path(values[key]).expanduser()).resolve()

    shape = tuple(int(v) for v in values["IMAGE_SIZE"].split(","))
    if len(shape) != 2 or min(shape) < 32:
        raise ValueError("IMAGE_SIZE must be height,width, both at least 32.")
    cfg = Settings(location("RAW_DIR"), location("PROCESSED_DIR"), location("RUNS_DIR"),
                   location("DEPTH_WEIGHTS"), values["DEPTH_ENCODER"], read_class_names(location("CLASS_MAP")),
                   shape, values["BACKBONE"], values["OPTIMIZER"], float(values["LEARNING_RATE"]),
                   int(values["EPOCHS"]), int(values["BATCH_SIZE"]), float(values["VAL_SPLIT"]), int(values["SEED"]))
    if cfg.depth_encoder not in {"vits", "vitb", "vitl"} or cfg.backbone not in {"mobilenetv2", "resnet50", "efficientnetb0"}:
        raise ValueError("Unknown DEPTH_ENCODER or BACKBONE in configuration.")
    if cfg.optimizer not in {"adam", "sgd", "rmsprop"} or not 0 < cfg.learning_rate < float("inf"):
        raise ValueError("Set OPTIMIZER to adam, sgd or rmsprop and use a positive finite LEARNING_RATE.")
    if min(cfg.batch_size, cfg.epochs) < 1 or not 0 < cfg.val_split < 1 or not 0 <= cfg.seed < 2**31:
        raise ValueError("Check batch size, epoch count, validation fraction and seed in the configuration.")
    return cfg
