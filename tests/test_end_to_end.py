import json

import numpy as np
import pytest

import preprocess
from config import load_config
from src import evaluate, predict, trainer
from src.data_loader import cli
from src.data_loader.io_utils import save_image


def test_public_pipeline_with_synthetic_photographs(tmp_path, monkeypatch, image, depth):
    cfg = load_config()
    raw, data, run = tmp_path / "raw", tmp_path / "processed", tmp_path / "run"
    for label, name in enumerate(cfg.class_names):
        folder = raw / name
        folder.mkdir(parents=True)
        for player in range(2):
            bgr = image.copy()
            bgr[10:20, 10:17] = [player * 30 + 70, label * 10, 170]
            save_image(folder / f"CLUB_test_player{player}_p{label}_2324.png", bgr)
    weights = tmp_path / "depth-test.pth"
    weights.write_bytes(b"synthetic depth double")
    monkeypatch.setattr(cli, "load_depth_model", lambda *args: depth)
    monkeypatch.setattr(predict, "load_depth_model", lambda *args: depth)
    preprocess.main(["--raw", str(raw), "--output", str(data), "--weights", str(weights),
                     "--encoder", "vits", "--size", "32", "48", "--device", "cpu"])
    args = ["--dataset", str(data), "--run", str(run), "--epochs", "1", "--batch-size", "8",
            "--size", "32", "48", "--val-split", "0.5", "--no-pretrained"]
    trainer.main(args)
    with pytest.raises(SystemExit):
        trainer.main(args)
    assert all((run / f).is_file() for f in ("best.keras", "final.keras", "split.json", "class_indices.json",
                                              "history.json", "training_log.csv", "train_config.json"))
    manifest = json.loads((run / "split.json").read_text())
    assert len(manifest["train"]) == len(manifest["validation"]) == 17
    checkpoint = str(run / "best.keras")
    out = tmp_path / "report"
    report = evaluate.main(["--model", checkpoint, "--dataset", str(data), "--batch-size", "4", "--output", str(out)])
    assert report["samples"] == 17 and np.sum(report["confusion_matrix"]) == 17
    assert (out / "confusion_matrix.png").stat().st_size and json.loads((out / "metrics.json").read_text()) == report
    key = manifest["validation"][0]
    raw_scores = predict.main(["--model", checkpoint, "--image", str(raw / (key + ".png")),
                               "--weights", str(weights), "--device", "cpu", "--top", "17"])
    processed = predict.main(["--model", checkpoint, "--sample", key, "--dataset", str(data), "--top", "17"])
    assert raw_scores == processed and len(raw_scores) == 17
    assert sum(i["probability"] for i in processed) == pytest.approx(1, abs=1e-5)
    external_raw = tmp_path / "external_raw"
    external = tmp_path / "external_processed"
    folder = external_raw / cfg.class_names[0]
    folder.mkdir(parents=True)
    save_image(folder / "CLUB_unseen_player_c_2324.png", image)
    preprocess.main(["--raw", str(external_raw), "--output", str(external), "--weights", str(weights),
                     "--encoder", "vits", "--size", "32", "48", "--device", "cpu"])
    heldout = evaluate.main(["--model", checkpoint, "--dataset", str(external), "--external"])
    assert heldout["partition"] == "external" and heldout["samples"] == 1
    weights.write_bytes(b"wrong depth checkpoint")
    with pytest.raises(SystemExit):
        predict.main(["--model", checkpoint, "--image", str(raw / (key + ".png")), "--weights", str(weights)])
    with pytest.raises(SystemExit):
        evaluate.main(["--model", checkpoint, "--external"])
    with pytest.raises(SystemExit):
        evaluate.main(["--model", checkpoint, "--external", "--dataset", str(data)])
