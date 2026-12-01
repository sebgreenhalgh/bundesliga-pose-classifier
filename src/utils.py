"""Run metadata, model input checks, and validation membership."""

import hashlib
import json
from pathlib import Path


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")


def file_digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def input_size(model, names):
    shape = model.input_shape
    if not isinstance(shape, tuple) or len(shape) != 4 or shape[-1] != 5 or None in shape[1:3]:
        raise ValueError(f"This pipeline needs a fixed H x W x 5 checkpoint. Model expects {shape}.")
    if model.output_shape != (None, len(names)):
        raise ValueError(f"Class mapping has {len(names)} entries but model output shape is {model.output_shape}.")
    return tuple(shape[1:3])


def validation_samples(samples, manifest):
    train, val = manifest["train"], manifest["validation"]
    keys = set(train) | set(val)
    by_key = {s.key: s for s in samples}
    if not train or not val or len(keys) != len(train) + len(val):
        raise ValueError("Invalid split.json: empty partition, repeated sample or train/validation overlap.")
    if keys != set(by_key):
        raise ValueError("Dataset membership differs from split.json. Supply the original processed tree "
                         "or explicitly evaluate an independent labeled set using --external.")
    return [by_key[key] for key in val]
