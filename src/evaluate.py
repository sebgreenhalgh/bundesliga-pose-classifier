"""Evaluate a saved classifier on its complete validation split or a separate labeled tree."""

import argparse
import json
from pathlib import Path

from config import load_config
from src.checkpoint import load_checkpoint
from src.data_loader.dataset_builder import discover_samples, make_dataset, player_id
from src.evaluator import evaluate_model, plot_confusion_matrix
from src.utils import validation_samples, write_json


def main(argv=None):
    cfg = load_config()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--class-map", type=Path, help="Defaults to class_indices.json beside the checkpoint.")
    p.add_argument("--dataset", type=Path, help="Defaults to PROCESSED_DIR for a saved split.")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--split-file", type=Path, help="Defaults to split.json beside the checkpoint.")
    group.add_argument("--external", action="store_true", help="Score all samples in an independently held-out labeled tree.")
    p.add_argument("--batch-size", type=int, default=cfg.batch_size)
    p.add_argument("--output", type=Path, help="New directory for metrics.json and a confusion matrix PNG.")
    args = p.parse_args(argv)
    if args.batch_size < 1:
        p.error("--batch-size must be positive.")
    if args.external and args.dataset is None:
        p.error("--external requires an explicit --dataset path.")
    if args.output and args.output.exists():
        p.error(f"Output directory exists: {args.output}. Choose a new directory.")
    split_file = args.split_file or args.model.with_name("split.json")
    if not args.external and not split_file.is_file():
        p.error(f"Validation manifest missing: {split_file}. Supply --split-file or use --external with a known holdout.")
    model, names, size = load_checkpoint(args.model, args.class_map)
    root = args.dataset or cfg.processed_dir
    samples = discover_samples(root, names)
    train_config = args.model.with_name("train_config.json")
    recipe = json.loads(train_config.read_text(encoding="utf-8")).get("preprocessing") if train_config.is_file() else None
    if recipe:
        dataset_info = root / "preprocessing.json"
        actual = json.loads(dataset_info.read_text(encoding="utf-8")) if dataset_info.is_file() else {}
        if any(actual.get(k) != recipe[k] for k in ("format_version", "image_size", "encoder", "weights_sha256")):
            p.error("Dataset preprocessing differs from the training run. Supply a tree made with its recorded recipe.")
    if split_file.is_file():
        manifest = json.loads(split_file.read_text(encoding="utf-8"))
        if not args.external:
            samples = validation_samples(samples, manifest)
        else:
            key = player_id if manifest["method"] == "player" else str
            trained = {key(k) for k in manifest["train"]}
            if any(key(s.key) in trained for s in samples):
                p.error("External evaluation set overlaps the training partition.")
    ds = make_dataset(samples, size, len(names), args.batch_size)
    report = evaluate_model(model, ds, names)
    report["partition"] = "external" if args.external else "validation"
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / "metrics.json", report)
        plot_confusion_matrix(report["confusion_matrix"], names, args.output / "confusion_matrix.png")
    print(json.dumps({k: report[k] for k in ("partition", "samples", "accuracy", "f1_weighted")}))
    return report


if __name__ == "__main__":
    main()
