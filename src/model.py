# model.py
# ------------------------------------------------------------------------------
# RGB(3) + Mask(1) + Depth(1) => (H, W, 5) input
# 1x1 Conv fuser maps 5 -> 3 so we can use ImageNet-pretrained backbones.
# Supports: ResNet50 (default), EfficientNetB0, MobileNetV2.
# Keras 3 safe: backbone built with pooling=None; GAP/GMP added outside.
# ------------------------------------------------------------------------------

from typing import Optional, Tuple, Dict, Callable
try:
    import tensorflow as tf
except ImportError as exc:
    raise ImportError("Model training and prediction require TensorFlow. Use CPython 3.12 and install requirements.txt.") from exc
from tensorflow.keras import layers, models, regularizers

# ---- Prefer TF-Keras (avoids weights/graph drift under Keras 3) ----
from tensorflow.keras.applications import ResNet50, MobileNetV2, EfficientNetB0
from tensorflow.keras.applications.resnet import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mbv2_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as eff_preprocess


# Registry of backbones and their preprocessors
_BACKBONES: Dict[str, Tuple[Callable, Callable]] = {
    "resnet50": (ResNet50, resnet_preprocess),
    "mobilenetv2": (MobileNetV2, mbv2_preprocess),
    "efficientnetb0": (EfficientNetB0, eff_preprocess),
}


def _get_backbone(
    name: str,
    weights: Optional[str],
    trainable: bool = True,
    freeze_until: Optional[int] = None,
) -> tf.keras.Model:
    """
    Create a standalone backbone (include_top=False, pooling=None).
    We'll call it later on our preprocessed tensor to avoid Keras weight-loading
    mismatches when passing `input_tensor` directly.
    """
    lname = name.lower()
    if lname not in _BACKBONES:
        raise ValueError(f"Unsupported backbone '{name}'. Choose from {list(_BACKBONES.keys())}.")

    BackboneCls, _ = _BACKBONES[lname]
    backbone = BackboneCls(
        include_top=False,
        weights=weights,
        input_shape=(None, None, 3),  # 3‑channel RGB feature flow after fuser
        pooling=None,
    )
    backbone.trainable = trainable

    # Optional staged freezing: freeze first N layers
    if trainable and freeze_until is not None and freeze_until > 0:
        for i, layer in enumerate(backbone.layers):
            layer.trainable = i >= freeze_until

    return backbone



@tf.keras.utils.register_keras_serializable(package="Bundesliga")
class BackbonePreprocessing(layers.Layer):
    """Serializable version of the competition backbone's pixel transform."""

    def __init__(self, backbone_name, **kwargs):
        super().__init__(**kwargs)
        self.backbone_name = backbone_name.lower()
        if self.backbone_name not in _BACKBONES:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

    def call(self, inputs):
        return _BACKBONES[self.backbone_name][1](inputs)

    def get_config(self):
        return {**super().get_config(), "backbone_name": self.backbone_name}


def build_model(
    num_classes: int,
    input_shape: Tuple[int, int, int] = (224, 224, 5),
    backbone_name: str = "resnet50",
    use_pretrained: bool = True,
    use_channel_fuser: bool = True,    # keep True for (5->3)
    fuser_out_channels: int = 3,       # must remain 3 for RGB backbones
    fuser_kernel_size: int = 1,
    fuser_activation: Optional[str] = None,  # usually None; let backbone handle activations
    l2_weight: float = 1e-5,
    dropout: float = 0.2,
    global_pooling: str = "avg",       # "avg" | "max"
    trainable_backbone: bool = True,
    freeze_until: Optional[int] = None,
) -> tf.keras.Model:
    """
    Build a model that ingests (H, W, 5) tensors (RGB+Mask+Depth).
    With use_channel_fuser=True, a 1x1 Conv maps 5->3 so we can use ImageNet weights.
    """
    if use_channel_fuser and input_shape[-1] != 5:
        raise ValueError(f"Expected a 5-channel input for (RGB+Mask+Depth), got input_shape={input_shape}.")

    inputs = layers.Input(shape=input_shape, name="input_5ch")
    x = inputs

    # ---- Channel fuser: [R,G,B,M,D] -> pseudo-RGB ----
    if use_channel_fuser:
        x = layers.Conv2D(
            filters=fuser_out_channels,
            kernel_size=fuser_kernel_size,
            padding="same",
            use_bias=True,
            kernel_initializer="he_normal",
            name="fuser_5to3",
        )(x)
        if fuser_activation:
            x = layers.Activation(fuser_activation, name="fuser_activation")(x)

    # Safety: pretrained RGB backbones expect 3 channels post-fuser
    if x.shape[-1] != 3:
        raise ValueError(f"Backbone expects 3 channels after fuser; got {x.shape[-1]}.")

    # ---- Preprocessing specific to backbone ----
    x = BackbonePreprocessing(backbone_name, name=f"{backbone_name}_preprocess")(x)

    # ---- Backbone: build standalone, then call it on `x` ----
    weights = "imagenet" if use_pretrained else None
    backbone = _get_backbone(
        backbone_name,
        weights=weights,
        trainable=trainable_backbone,
        freeze_until=freeze_until,
    )

    # Call the backbone on the preprocessed tensor
    feat = backbone(x)

    # ---- Global pooling outside the backbone ----
    if global_pooling == "avg":
        feat = layers.GlobalAveragePooling2D(name="backbone_gap")(feat)
    elif global_pooling == "max":
        feat = layers.GlobalMaxPooling2D(name="backbone_gmp")(feat)
    else:
        raise ValueError("global_pooling must be 'avg' or 'max'")

    if dropout and dropout > 0:
        feat = layers.Dropout(dropout, name="head_dropout")(feat)

    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        kernel_regularizer=regularizers.l2(l2_weight) if l2_weight and l2_weight > 0 else None,
        name="predictions",
        dtype="float32",
    )(feat)

    model = models.Model(inputs=inputs, outputs=outputs, name=f"{backbone_name}_rgb_mask_depth")
    return model



def compile_model(
    model: tf.keras.Model,
    lr: float = 1e-3,
    label_smoothing: float = 0.0,
    metrics: Optional[list] = None,
    optimizer="adam",
):
    """Compile with sensible defaults for multiclass classification."""
    if metrics is None:
        metrics = [
            tf.keras.metrics.CategoricalAccuracy(name="acc"),
            tf.keras.metrics.TopKCategoricalAccuracy(k=5, name="top5"),
        ]
    loss = tf.keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing)
    optimizer = tf.keras.optimizers.get(optimizer)
    optimizer.learning_rate = lr
    model.compile(optimizer=optimizer, loss=loss, metrics=metrics)
    return model


# Self-test (optional)
if __name__ == "__main__":
    m = build_model(
        num_classes=17,
        input_shape=(224, 224, 5),
        backbone_name="mobilenetv2",
        use_pretrained=False,
        use_channel_fuser=True,
        dropout=0.3,
        trainable_backbone=True,
        freeze_until=None,
    )
    m = compile_model(m, lr=1e-3, label_smoothing=0.0)
    m.summary()
