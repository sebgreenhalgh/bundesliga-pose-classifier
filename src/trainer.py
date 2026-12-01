"""Train the five-channel classifier and record the precise validation membership."""

import argparse
import json
from datetime import datetime
from pathlib import Path

from config import load_config
from src.data_loader.dataset_builder import discover_samples, make_dataset, split_samples
from src.utils import write_json


def train(cfg, dataset, run, *, split="player", pretrained=True, mixed_precision=False):
    from src.model import build_model, compile_model, tf

    samples = discover_samples(dataset, cfg.class_names, require_all=True)
    train_samples, val = split_samples(samples, cfg.val_split, cfg.seed, split)
    source = Path(dataset) / "preprocessing.json"
    provenance = json.loads(source.read_text()) if source.exists() else None
    if provenance and (provenance["format_version"] != 1 or tuple(provenance["image_size"]) != cfg.image_size):
        raise ValueError("Use the processed tree's recorded image size and format for training.")
    run = Path(run)
    run.mkdir(parents=True, exist_ok=False)
    write_json(run / "class_indices.json", {name: i for i, name in enumerate(cfg.class_names)})
    write_json(run / "split.json", {"method": split, "seed": cfg.seed, "train": [s.key for s in train_samples],
                                    "validation": [s.key for s in val]})
    write_json(run / "train_config.json", {
        "image_size": cfg.image_size, "seed": cfg.seed, "backbone": cfg.backbone, "optimizer": cfg.optimizer,
        "learning_rate": cfg.learning_rate, "epochs": cfg.epochs, "batch_size": cfg.batch_size,
        "validation_fraction": cfg.val_split, "pretrained": pretrained, "mixed_precision": mixed_precision,
        "preprocessing": provenance, "tensorflow": tf.__version__, "keras": tf.keras.__version__,
    })
    tf.keras.utils.set_random_seed(cfg.seed)
    tf.config.experimental.enable_op_determinism()
    tf.keras.mixed_precision.set_global_policy("mixed_float16" if mixed_precision else "float32")
    n = len(cfg.class_names)
    train_ds = make_dataset(train_samples, cfg.image_size, n, cfg.batch_size, shuffle_seed=cfg.seed)
    val_ds = make_dataset(val, cfg.image_size, n, cfg.batch_size)
    # Apply the same transform to all five planes. Nearest interpolation keeps masks discrete.
    augment = tf.keras.Sequential([
        tf.keras.layers.RandomRotation(0.1, interpolation="nearest", seed=cfg.seed),
        tf.keras.layers.RandomZoom(0.1, interpolation="nearest", seed=cfg.seed + 1),
    ])
    train_ds = train_ds.map(lambda x, y: (augment(x, training=True), y), num_parallel_calls=1)
    model = build_model(n, (*cfg.image_size, 5), backbone_name=cfg.backbone, use_pretrained=pretrained)
    compile_model(model, lr=cfg.learning_rate, optimizer=cfg.optimizer, metrics=[
        tf.keras.metrics.CategoricalAccuracy(name="categorical_accuracy"),
        tf.keras.metrics.TopKCategoricalAccuracy(k=min(3, n), name="top3"),
    ])
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(run / "best.keras", monitor="val_categorical_accuracy", mode="max", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=3, factor=0.5),
        tf.keras.callbacks.CSVLogger(run / "training_log.csv"),
    ]
    history = model.fit(train_ds, validation_data=val_ds, epochs=cfg.epochs, callbacks=callbacks, verbose=2)
    model.save(run / "final.keras")
    write_json(run / "history.json", history.history)
    return run


def main(argv=None):
    from dataclasses import replace

    cfg = load_config()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=cfg.processed_dir)
    p.add_argument("--run", type=Path, help="New run directory. Defaults to a timestamp under RUNS_DIR.")
    p.add_argument("--backbone", choices=("mobilenetv2", "resnet50", "efficientnetb0"), default=cfg.backbone)
    p.add_argument("--optimizer", choices=("adam", "sgd", "rmsprop"), default=cfg.optimizer)
    p.add_argument("--lr", type=float, default=cfg.learning_rate)
    p.add_argument("--epochs", type=int, default=cfg.epochs)
    p.add_argument("--batch-size", type=int, default=cfg.batch_size)
    p.add_argument("--seed", type=int, default=cfg.seed)
    p.add_argument("--val-split", type=float, default=cfg.val_split)
    p.add_argument("--size", type=int, nargs=2, default=cfg.image_size, metavar=("HEIGHT", "WIDTH"))
    p.add_argument("--split", choices=("player", "image"), default="player")
    p.add_argument("--no-pretrained", action="store_true", help="Random initialization; disables ImageNet download.")
    p.add_argument("--mixed-precision", action="store_true")
    args = p.parse_args(argv)
    if min(args.epochs, args.batch_size) < 1 or min(args.size) < 32 or not 0 < args.lr < float("inf"):
        p.error("Use positive epochs/batch size/learning rate and height and width >= 32.")
    if not 0 <= args.seed < 2**31 - 1 or not 0 < args.val_split < 1:
        p.error("Use a nonnegative seed below 2147483647 and a validation fraction between zero and one.")
    cfg = replace(cfg, backbone=args.backbone, optimizer=args.optimizer, learning_rate=args.lr, epochs=args.epochs,
                  batch_size=args.batch_size, seed=args.seed, val_split=args.val_split, image_size=tuple(args.size))
    run = args.run or cfg.runs_dir / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if run.exists():
        p.error(f"Run directory already exists: {run}. Choose a new --run.")
    result = train(cfg, args.dataset, run, split=args.split, pretrained=not args.no_pretrained,
                   mixed_precision=args.mixed_precision)
    print(f"Saved classifier and split to {result}")
    return result


if __name__ == "__main__":
    main()
