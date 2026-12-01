import json

import numpy as np
import pytest

from config import DEFAULT_CONFIG, load_config, read_class_names
from src.data_loader.cli import preprocess_tree
from src.data_loader.dataset_builder import Sample, discover_samples, load_sample, player_id, split_samples
from src.data_loader.depth_utils import get_depth, load_depth_model, normalize_depth
from src.data_loader.io_utils import read_image, resize_with_padding, save_image
from src.data_loader.preprocessing import preprocess_image
from src.data_loader.segmentation import improved_segmentation
from src.utils import validation_samples


def test_portable_configuration_and_recorded_class_order(tmp_path, monkeypatch):
    cfg = load_config(DEFAULT_CONFIG)
    assert len(cfg.class_names) == 17 and cfg.class_names[0] == "celebration" and cfg.class_names[13] == "hero"
    mapping = tmp_path / "map.json"
    mapping.write_text('{"right": 1, "left": 0}')
    local = tmp_path / "config.txt"
    local.write_text(DEFAULT_CONFIG.read_text().replace("config/class_indices.json", "map.json")
                     .replace("224,224", "48,64").replace("OPTIMIZER=adam", "OPTIMIZER=sgd"))
    monkeypatch.setenv("BUNDESLIGA_CONFIG", str(local))
    cfg = load_config()
    assert cfg.class_names == ("left", "right") and cfg.optimizer == "sgd" and cfg.image_size == (48, 64)
    assert cfg.processed_dir == tmp_path / "dataset/processed_v2"
    local.write_text(local.read_text() + "\nSEED=2")
    with pytest.raises(ValueError, match="unique"):
        load_config()
    mapping.write_text('{"left":0,"right":0}')
    with pytest.raises(ValueError, match="contiguous"):
        read_class_names(mapping)


def test_resize_color_depth_and_disk_roundtrip(tmp_path, image, depth):
    raw = tmp_path / "raw"
    (raw / "pose").mkdir(parents=True)
    file = raw / "pose" / "club_test_player_c_2324.png"
    save_image(file, image)
    np.testing.assert_array_equal(read_image(file), image)
    x = preprocess_image(file, (40, 72), depth_model=depth)
    assert x.shape == (40, 72, 5) and x.dtype == np.uint8
    assert tuple(x[20, 36, :3]) == (180, 50, 30)
    assert x[20, 36, 3] == 255 and np.all(x[:, 0] == 0)
    assert set(np.unique(x[:, :, 3])) == {0, 255}
    np.testing.assert_array_equal(x[:, :, 4], resize_with_padding(get_depth(image, depth), (40, 72)))
    out = tmp_path / "processed"
    assert preprocess_tree(raw, out, ["pose"], (40, 72), depth, {"encoder": "stub"}) == 1
    sample, = discover_samples(out, ["pose"])
    np.testing.assert_array_equal(load_sample(sample, (40, 72)), x)
    with pytest.raises(ValueError, match="new processed"):
        preprocess_tree(raw, out, ["pose"], (40, 72), depth, {})
    assert json.loads((out / "preprocessing.json").read_text())["samples"] == 1


@pytest.mark.parametrize("layout", ["prefix", "planes"])
def test_historical_formats_and_partial_triplets(tmp_path, layout):
    d = tmp_path / "pose"
    d.mkdir()
    gray = np.full((40, 64), 100, np.uint8)
    rgb = np.dstack((gray, gray+10, gray+20))
    if layout == "prefix":
        save_image(d / "filter_a.png", rgb[:, :, ::-1])
        mask, depth = d / "segmask_a.png", d / "depth_a.png"
    else:
        for i, plane in enumerate("RGB"):
            save_image(d / f"a_{plane}.png", rgb[:, :, i])
        mask, depth = d / "a_M.png", d / "a_D.png"
        save_image(d / "a_BW.png", gray)
    save_image(mask, np.full_like(gray, 255))
    with pytest.raises(ValueError, match="Incomplete"):
        discover_samples(tmp_path, ["pose"])
    save_image(depth, gray)
    sample, = discover_samples(tmp_path, ["pose"])
    x = load_sample(sample, (40, 64))
    np.testing.assert_array_equal(x[0, 0], [100, 110, 120, 255, 100])
    assert x.dtype == np.float32
    with pytest.raises(ValueError, match="required classes"):
        discover_samples(tmp_path, ["pose", "missing"], require_all=True)


def test_masks_depth_and_bad_inputs(tmp_path, image):
    assert not improved_segmentation(np.full((32, 54, 3), 128, np.uint8)).any()
    assert improved_segmentation(image[:, :, ::-1])[23, 12] == 255
    assert set(np.unique(normalize_depth(np.array([[-1, 1]], dtype=np.float32)))) == {0, 255}
    assert not normalize_depth(np.ones((4, 6))).any()
    with pytest.raises(ValueError, match="finite"):
        normalize_depth([[np.nan]])
    with pytest.raises(FileNotFoundError, match="weights"):
        load_depth_model(tmp_path / "missing.pth", "vitl", "cpu")
    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"bad")
    with pytest.raises(ValueError, match="decode"):
        read_image(corrupt)
    with pytest.raises(FileNotFoundError):
        read_image(tmp_path / "missing.png")


def test_player_split_manifest_and_cropped_headshot():
    samples = [Sample(f"pose{c}/CLUB_surname_player{n}_p{c}_2324", c, ())
               for c in range(3) for n in range(8)]
    a, b = split_samples(samples, 0.25, 16)
    assert (a, b) == split_samples(list(reversed(samples)), 0.25, 16)
    assert {player_id(s.key) for s in a}.isdisjoint(player_id(s.key) for s in b)
    assert {s.label for s in a} == {s.label for s in b} == {0, 1, 2}
    assert player_id("head_shot/B04_test_name_o_2324_1000x1000") == player_id("hero/FCB_test_name_h_2324 ")
    manifest = {"train": [s.key for s in a], "validation": [s.key for s in b]}
    assert validation_samples(list(reversed(samples)), manifest) == b
    with pytest.raises(ValueError, match="overlap"):
        validation_samples(samples, {**manifest, "train": manifest["train"] + manifest["validation"][:1]})
    with pytest.raises(ValueError, match="membership"):
        validation_samples(samples[:-1], manifest)
    with pytest.raises(ValueError, match="identify player"):
        player_id("pose/photo")


def test_failed_preprocessing_never_publishes_partial_data(tmp_path, image, depth):
    raw, output = tmp_path / "raw", tmp_path / "out"
    (raw / "pose").mkdir(parents=True)
    save_image(raw / "pose/a.png", image)
    (raw / "pose/z.png").write_bytes(b"broken")
    with pytest.raises(ValueError, match="decode"):
        preprocess_tree(raw, output, ["pose"], (32, 48), depth, {})
    assert not output.exists()


def test_vendored_input_uses_model_device_and_bgr():
    torch = pytest.importorskip("torch")
    from src.depth_anything_v2.dpt import DepthAnythingV2
    bgr = np.zeros((28, 42, 3), np.uint8)
    bgr[:, :, 2] = 255
    tensor, size = DepthAnythingV2.image2tensor(torch.nn.Linear(1, 1), bgr, input_size=28)
    assert size == (28, 42) and tensor.device.type == "cpu"
    np.testing.assert_allclose(tensor[0, :, 0, 0].numpy(), [(1-.485)/.229, -.456/.224, -.406/.225], rtol=1e-5)


def test_weights_are_loaded_strictly_on_cpu(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from src.depth_anything_v2 import dpt
    file = tmp_path / "small.pth"
    target = torch.nn.Linear(1, 1)
    target.weight.data.fill_(2.75)
    torch.save(target.state_dict(), file)
    monkeypatch.setattr(dpt, "DepthAnythingV2", lambda **kwargs: torch.nn.Linear(1, 1))
    loaded = load_depth_model(file, "vits", "cpu")
    assert not loaded.training and loaded.weight.item() == 2.75
    bad = tmp_path / "wrong.pth"
    torch.save({"wrong": target.weight}, bad)
    with pytest.raises(ValueError, match="state dict"):
        load_depth_model(bad, "vits", "cpu")
    load_depth_model.cache_clear()
