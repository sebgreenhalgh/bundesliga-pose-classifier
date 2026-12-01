"""Create a new, complete processed tree without overwriting existing artifacts."""

import argparse
import tempfile
from pathlib import Path

import cv2

from config import load_config
from src.utils import file_digest, write_json
from .depth_utils import ENCODERS, load_depth_model
from .io_utils import save_image
from .preprocessing import preprocess_image


def preprocess_tree(raw_dir, output, names, size, depth_model, provenance):
    raw_dir, output = Path(raw_dir).resolve(), Path(output).resolve()
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw dataset missing: {raw_dir}. Expected one directory per pose.")
    if output.exists() or output.is_relative_to(raw_dir):
        raise ValueError(f"Use a new processed output path outside the raw image tree: {output}")
    folders = {p.name for p in raw_dir.iterdir() if p.is_dir() and not p.name.startswith(".")}
    unknown = folders - set(names)
    if not folders or unknown:
        raise ValueError(f"Expected configured pose folders in {raw_dir}. Unknown classes: {sorted(unknown)}.")
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with tempfile.TemporaryDirectory(prefix=".pose-prep-", dir=output.parent) as temp:
        stage = Path(temp) / "complete"
        for name in names:
            if name not in folders:
                continue
            dest = stage / name
            dest.mkdir(parents=True)
            files = sorted(p for p in (raw_dir / name).iterdir() if p.is_file()
                           and not p.name.startswith(".") and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"})
            if not files:
                raise ValueError(f"No raw images in {raw_dir / name}")
            for file in files:
                x = preprocess_image(file, size, depth_model=depth_model)
                save_image(dest / f"{file.stem}_filter.png", cv2.cvtColor(x[:, :, :3], cv2.COLOR_RGB2BGR))
                save_image(dest / f"{file.stem}_segmask.png", x[:, :, 3])
                save_image(dest / f"{file.stem}_depth.png", x[:, :, 4])
                count += 1
        write_json(stage / "preprocessing.json", {**provenance, "format_version": 1, "image_size": list(size), "samples": count})
        stage.rename(output)
    return count


def main(argv=None):
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=cfg.raw_dir)
    parser.add_argument("--output", type=Path, default=cfg.processed_dir)
    parser.add_argument("--size", type=int, nargs=2, default=cfg.image_size, metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--weights", type=Path, default=cfg.depth_weights)
    parser.add_argument("--encoder", choices=ENCODERS, default=cfg.depth_encoder)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args(argv)
    if min(args.size) < 32:
        parser.error("Both dimensions must be at least 32.")
    if not args.raw.is_dir() or args.output.exists():
        parser.error(f"Check raw directory {args.raw} and choose a new output directory ({args.output}).")
    model = load_depth_model(args.weights, args.encoder, args.device)
    provenance = {"encoder": args.encoder, "weights_sha256": file_digest(args.weights)}
    n = preprocess_tree(args.raw, args.output, cfg.class_names, tuple(args.size), model, provenance)
    print(f"Wrote {n} complete RGB/mask/depth triplets to {args.output}.")


if __name__ == "__main__":
    main()
