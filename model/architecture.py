from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2


def build_mask_detector(input_shape=(224, 224, 3)) -> models.Model:
    """Build a transfer-learning mask classifier on MobileNetV2."""
    base = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False

    inputs = layers.Input(shape=input_shape)
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="mask_probability")(x)

    return models.Model(inputs=inputs, outputs=outputs, name="mask_detector")
