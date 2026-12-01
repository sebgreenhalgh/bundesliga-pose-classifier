"""Predict poses for a raw BGR-readable photograph or an existing processed sample."""

import argparse
import json
from pathlib import Path

import numpy as np

from config import load_config
from src.checkpoint import load_checkpoint
from src.data_loader.dataset_builder import discover_samples, load_sample
from src.data_loader.depth_utils import ENCODERS, load_depth_model
from src.data_loader.preprocessing import preprocess_image
from src.utils import file_digest


def predict(model, x, names, top):
    scores = np.asarray(model(x[np.newaxis].astype(np.float32), training=False))[0]
    if scores.shape != (len(names),) or not np.isfinite(scores).all():
        raise ValueError("Model did not return one finite score per class.")
    order = np.argsort(-scores, kind="stable")[:top]
    return [{"pose": names[i], "probability": float(scores[i])} for i in order]


def main(argv=None):
    cfg = load_config()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--class-map", type=Path)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="Raw photograph. Requires depth weights.")
    source.add_argument("--sample", help="Processed class/stem, e.g. celebration/CLUB_player_c_2324.")
    p.add_argument("--dataset", type=Path, default=cfg.processed_dir, help="Root for --sample.")
    p.add_argument("--weights", type=Path, default=cfg.depth_weights)
    p.add_argument("--encoder", choices=ENCODERS)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--top", type=int, default=3)
    args = p.parse_args(argv)
    model, names, size = load_checkpoint(args.model, args.class_map)
    if not 1 <= args.top <= len(names):
        p.error(f"--top must be between 1 and {len(names)}.")
    if args.sample:
        samples = {s.key: s for s in discover_samples(args.dataset, names)}
        if args.sample not in samples:
            p.error(f"Sample {args.sample!r} missing in {args.dataset}. Use its class/stem without a channel suffix.")
        x = load_sample(samples[args.sample], size)
    else:
        if not args.image.is_file():
            p.error(f"Raw photograph missing: {args.image}")
        meta = args.model.with_name("train_config.json")
        prep = json.loads(meta.read_text(encoding="utf-8")).get("preprocessing") if meta.is_file() else None
        if not prep:
            p.error("This checkpoint has no raw preprocessing provenance. Use --sample with its original processed channels.")
        encoder = args.encoder or prep["encoder"]
        if not args.weights.is_file():
            p.error(f"Missing depth weights: {args.weights}. Pass --weights with the training checkpoint.")
        if (prep["format_version"] != 1 or tuple(prep["image_size"]) != size or encoder != prep["encoder"]
                or file_digest(args.weights) != prep["weights_sha256"]):
            p.error("Raw preprocessing must match the training format, size, encoder and weight SHA-256.")
        depth = load_depth_model(args.weights, encoder, args.device)
        x = preprocess_image(args.image, size, depth_model=depth)
    predictions = predict(model, x, names, args.top)
    print(json.dumps(predictions))
    return predictions


if __name__ == "__main__":
    main()
