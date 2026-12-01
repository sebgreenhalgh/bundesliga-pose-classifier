"""Index files by photograph before loading pixels. Each Sample is one labeled image."""

import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from .io_utils import read_image, resize_with_padding


@dataclass(frozen=True)
class Sample:
    key: str                 # class/stem, stable across machines
    label: int
    planes: tuple[Path, ...]  # RGB, M, D or R, G, B, M, D


def channel_name(stem):
    for token in ("filter", "segmask", "depth"):
        if stem.startswith(token + "_"):
            return stem[len(token)+1:], token
        if stem.endswith("_" + token):
            return stem[:-len(token)-1], token
    base, _, channel = stem.rpartition("_")
    if base and channel in {"R", "G", "B", "M", "D", "BW"}:
        return base, {"M": "segmask", "D": "depth"}.get(channel, channel)
    raise ValueError(f"Unknown processed image {stem}.png. Point --dataset at a processed class tree.")


def discover_samples(root, class_names, *, require_all=False):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Processed dataset missing: {root}. Run preprocess.py or pass --dataset.")
    folders = {d.name for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")}
    if folders - set(class_names):
        raise ValueError(f"Unknown class directories in {root}: {sorted(folders - set(class_names))}")
    samples = []
    missing = []
    for label, name in enumerate(class_names):
        grouped = defaultdict(dict)
        for file in sorted((root / name).glob("*")):
            if not file.is_file() or file.name.startswith("."):
                continue
            if file.suffix.lower() in {".jpg", ".jpeg", ".bmp", ".webp"}:
                raise ValueError(f"Unexpected image {file}. Supply aligned processed PNG channels.")
            if file.suffix.lower() != ".png":
                continue
            stem, channel = channel_name(file.stem)
            if not stem or channel in grouped[stem]:
                raise ValueError(f"Empty sample ID or duplicate {channel} for {name}/{stem}: {file}")
            grouped[stem][channel] = file
        if not grouped:
            missing.append(name)
        for stem, files in sorted(grouped.items()):
            channels = ("filter", "segmask", "depth") if "filter" in files else ("R", "G", "B", "segmask", "depth")
            if set(files) - {"BW"} != set(channels):
                raise ValueError(f"Incomplete or ambiguous channels for {name}/{stem}: {sorted(files)}. Expected {channels}.")
            samples.append(Sample(f"{name}/{stem}", label, tuple(files[c] for c in channels)))
    if require_all and missing:
        raise ValueError(f"No samples for required classes: {', '.join(missing)}. Supply a complete processed dataset.")
    if not samples:
        raise ValueError(f"No aligned RGB, mask and depth samples in {root}.")
    return samples


def _plane(path):
    plane = read_image(path, cv2.IMREAD_UNCHANGED)
    if plane.ndim != 2 or plane.dtype != np.uint8:
        raise ValueError(f"Expected a single-channel 8-bit PNG: {path}")
    return plane


def load_sample(sample, image_size):
    planes = sample.planes
    if len(planes) == 3:
        bgr = read_image(planes[0], cv2.IMREAD_UNCHANGED)
        if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[-1] != 3:
            raise ValueError(f"Expected an 8-bit RGB PNG: {planes[0]}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    else:
        rgb = np.stack([_plane(p) for p in planes[:3]], axis=-1)
    mask, depth = _plane(planes[-2]), _plane(planes[-1])
    if not (rgb.shape[:2] == mask.shape == depth.shape):
        raise ValueError(f"Misaligned RGB, mask and depth dimensions for {sample.key}.")
    if rgb.shape[:2] != tuple(image_size):
        rgb = resize_with_padding(rgb, image_size)
        mask = resize_with_padding(mask, image_size, is_mask=True)
        depth = resize_with_padding(depth, image_size)
    # Values as stored, including the polarity of historical masks.
    return np.dstack((rgb, mask, depth)).astype(np.float32)


# Competition IDs encode club, player, pose, season, and sometimes headshot crop size.
_PLAYER = re.compile(r"[^_]+_(.+)_[^_]+_\d{4}(?:_\d+x\d+)?", re.IGNORECASE)


def player_id(key):
    match = _PLAYER.fullmatch(key.split("/", 1)[1].strip())
    if not match:
        raise ValueError(f"Cannot identify player in {key!r}. Use club_player_pose_2324 filenames "
                         "or select --split image for an explicitly image-level experiment.")
    return match[1].casefold()


def split_samples(samples, fraction, seed, mode="player"):
    if not 0 < fraction < 1:
        raise ValueError("Validation fraction must be strictly between zero and one.")
    samples = sorted(samples, key=lambda s: s.key)
    labels = np.array([s.label for s in samples])
    indices = np.arange(len(samples))
    counts = np.bincount(labels)
    if mode == "image":
        train, val = train_test_split(indices, test_size=fraction, random_state=seed, stratify=labels)
    elif mode == "player":
        groups = [player_id(s.key) for s in samples]
        if len(set(groups)) < 2:
            raise ValueError("A player holdout needs at least two distinct players.")
        # Choose a seeded group holdout closest to the requested fraction per class.
        splitter = GroupShuffleSplit(n_splits=256, test_size=fraction, random_state=seed)
        best = None
        best_error = float("inf")
        for a, b in splitter.split(indices, labels, groups):
            held = np.bincount(labels[b], minlength=len(counts))
            if np.any(held == 0) or np.any(held == counts):
                continue
            error = np.mean(np.abs(held / counts - fraction))
            if error < best_error:
                best_error, best = error, (a, b)
        if best is None:
            raise ValueError("No player-disjoint split with every class on both sides. Check player IDs, class coverage and VAL_SPLIT.")
        train, val = best
    else:
        raise ValueError("Unknown split mode. Choose player or image.")
    return [samples[i] for i in sorted(train)], [samples[i] for i in sorted(val)]


def make_dataset(samples, image_size, num_classes, batch_size, *, shuffle_seed=None):
    """Stream one aligned image at a time; shuffle compact indices before decoding."""
    import tensorflow as tf

    def decode(index):
        s = samples[int(index)]
        return load_sample(s, image_size), np.int32(s.label)

    def decode_tensor(index):
        image, label = tf.numpy_function(decode, [index], (tf.float32, tf.int32))
        image.set_shape((*image_size, 5))
        label.set_shape(())
        return image, tf.one_hot(label, num_classes)

    ds = tf.data.Dataset.range(len(samples))
    if shuffle_seed is not None:
        ds = ds.shuffle(len(samples), seed=shuffle_seed, reshuffle_each_iteration=True)
    return ds.map(decode_tensor, num_parallel_calls=1).batch(batch_size).prefetch(1)
