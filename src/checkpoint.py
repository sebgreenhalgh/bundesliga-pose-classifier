"""Load current models and the known five-channel competition Lambda topology."""

import json
import zipfile
from pathlib import Path

import h5py

from config import read_class_names
from .utils import input_size


def _model_config(path):
    if path.suffix.lower() == ".keras":
        with zipfile.ZipFile(path) as archive:
            return json.loads(archive.read("config.json"))
    if path.suffix.lower() in {".h5", ".hdf5"}:
        with h5py.File(path, "r") as archive:
            if "model_config" not in archive.attrs:
                raise ValueError(f"{path} contains weights only. Supply a complete .keras or .h5 model.")
            return json.loads(archive.attrs["model_config"])
    raise ValueError("Expected a complete .keras or .h5 model.")


def _legacy_model(config, path):
    # Rebuild the recorded local model from known Keras primitives and load only weights.
    # This path never deserializes a Python Lambda or needs ImageNet access.
    from .model import build_model

    layers = config["config"]["layers"]
    types = [layer["class_name"] for layer in layers]
    cfgs = [layer["config"] for layer in layers]
    names = [c.get("name") for c in cfgs]
    pool = {"GlobalAveragePooling2D": "avg", "GlobalMaxPooling2D": "max"}
    backbone = names[2].removesuffix("_preprocess") if len(names) >= 3 else ""
    known = {"mobilenetv2", "resnet50", "efficientnetb0"}
    if (len(types) not in (6, 7) or types[:4] != ["InputLayer", "Conv2D", "Lambda", "Functional"]
            or types[4] not in pool or types[5:] not in (["Dense"], ["Dropout", "Dense"])
            or names[:2] != ["input_5ch", "fuser_5to3"] or backbone not in known
            or names[2] != f"{backbone}_preprocess" or not names[3].lower().startswith(backbone)
            or cfgs[1]["filters"] != 3 or cfgs[1]["kernel_size"] != [1, 1]
            or cfgs[1]["activation"] != "linear" or cfgs[-1]["activation"] != "softmax"
            or names[-1] != "predictions"):
        raise ValueError("Unrecognized legacy Lambda model. Use its original code and environment to export it.")
    shape = tuple(cfgs[0]["batch_shape"][1:])
    model = build_model(cfgs[-1]["units"], shape, backbone_name=backbone, use_pretrained=False,
                        dropout=cfgs[5]["rate"] if len(types) == 7 else 0, global_pooling=pool[types[4]])
    model.load_weights(path)
    return model


def load_checkpoint(path, class_map=None):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint missing: {path}. Pass --model pointing to a saved model.")
    names = read_class_names(class_map or path.with_name("class_indices.json"))
    config = _model_config(path)
    layers = config.get("config", {}).get("layers", [])
    if any(layer["class_name"] == "Lambda" for layer in layers):
        model = _legacy_model(config, path)
    else:
        from . import model as model_module  # registers BackbonePreprocessing
        model = model_module.tf.keras.models.load_model(path, compile=False, safe_mode=True)
    size = input_size(model, names)
    return model, names, size
