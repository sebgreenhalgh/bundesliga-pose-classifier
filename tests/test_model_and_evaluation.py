import numpy as np
import pytest

from src.evaluator import evaluate_model


def test_all_batches_and_absent_classes():
    def model(images, training):
        assert not training
        return images
    y = np.eye(3, dtype=np.float32)
    report = evaluate_model(model, [(y[[0, 0]], y[[0, 0]]), (y[[0]], y[[1]])], ["a", "b", "c"])
    assert report["samples"] == 3 and report["accuracy"] == pytest.approx(2/3)
    assert report["confusion_matrix"] == [[2, 0, 0], [1, 0, 0], [0, 0, 0]]
    assert report["classification_report"]["c"]["support"] == 0


@pytest.mark.parametrize("backbone", ["mobilenetv2", "resnet50", "efficientnetb0"])
def test_backbones_and_optimizer(backbone):
    import tensorflow as tf
    from src.model import build_model, compile_model

    tf.keras.backend.clear_session()
    model = build_model(17, (32, 48, 5), backbone_name=backbone, use_pretrained=False, trainable_backbone=False)
    assert model.input_shape == (None, 32, 48, 5) and model.output_shape == (None, 17)
    assert model.get_layer("fuser_5to3").kernel.shape == (1, 1, 5, 3)
    compile_model(model, lr=0.005, optimizer="sgd")
    assert type(model.optimizer).__name__ == "SGD" and float(model.optimizer.learning_rate.numpy()) == pytest.approx(.005)
    assert not any(isinstance(layer, tf.keras.layers.Lambda) for layer in model.layers)
    values = model(np.zeros((1, 32, 48, 5), np.float32), training=False).numpy()
    np.testing.assert_allclose(values.sum(axis=1), 1, atol=1e-5)


@pytest.mark.parametrize("extension", [".h5", ".keras"])
def test_legacy_lambda_reconstruction_matches_predictions(tmp_path, extension):
    import tensorflow as tf
    from src.model import build_model
    from src.checkpoint import load_checkpoint

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(21)
    base = build_model(2, (32, 48, 5), backbone_name="mobilenetv2", use_pretrained=False)
    # Match the historical external Lambda between the fuser and standalone backbone.
    x = base.input
    for layer in base.layers[1:]:
        if layer.name == "mobilenetv2_preprocess":
            x = tf.keras.layers.Lambda(lambda z: z / 127.5 - 1., name=layer.name)(x)
        else:
            x = layer(x)
    original = tf.keras.Model(base.input, x)
    file = tmp_path / ("legacy" + extension)
    original.save(file)
    (tmp_path / "class_indices.json").write_text('{"a":0,"b":1}')
    recovered, names, size = load_checkpoint(file)
    assert names == ("a", "b") and size == (32, 48)
    image = np.random.default_rng(42).integers(0, 256, (2, 32, 48, 5)).astype("float32")
    np.testing.assert_allclose(recovered(image, training=False), original(image, training=False), atol=1e-6)
    for saved, restored in zip(original.weights, recovered.weights, strict=True):
        np.testing.assert_array_equal(saved.numpy(), restored.numpy())
