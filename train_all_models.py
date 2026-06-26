from pathlib import Path
import json

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import (
    MobileNetV2,
    ResNet50,
    EfficientNetB0,
    DenseNet121
)


PROJECT_DIR = Path(__file__).resolve().parent

TRAIN_DIR = PROJECT_DIR / "dataset" / "train"
VAL_DIR = PROJECT_DIR / "dataset" / "validation"
MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"

MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 3

MODEL_NAMES = {
    "Simple CNN": "simple_cnn_clean.keras",
    "MobileNetV2": "mobilenetv2_clean.keras",
    "ResNet50": "resnet50_clean.keras",
    "EfficientNetB0": "efficientnetb0_clean.keras",
    "DenseNet121": "densenet121_clean.keras",
}


def load_datasets():
    print("Загрузка датасета...")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary",
        shuffle=True
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        VAL_DIR,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary",
        shuffle=False
    )

    print("Классы:", train_ds.class_names)
    print("Обычно: 0 = Closed_Eyes, 1 = Open_Eyes")

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=autotune)
    val_ds = val_ds.prefetch(buffer_size=autotune)

    return train_ds, val_ds


def build_simple_cnn():
    model = models.Sequential([
        layers.Input(shape=(224, 224, 3)),
        layers.Rescaling(1.0 / 255),

        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D(),

        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D(),

        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.MaxPooling2D(),

        layers.GlobalAveragePooling2D(),

        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),

        layers.Dense(1, activation="sigmoid")
    ], name="simple_cnn")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


def build_transfer_model(model_name, base_model_class):
    inputs = layers.Input(shape=(224, 224, 3))

    # Важно: без Lambda и без preprocess_input, чтобы модель нормально сохранялась и загружалась
    x = layers.Rescaling(1.0 / 255)(inputs)

    base_model = base_model_class(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)
    )

    base_model.trainable = False

    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = models.Model(inputs, outputs, name=model_name)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


def train_model(model_display_name, model, train_ds, val_ds):
    print("\n" + "=" * 70)
    print(f"Обучение модели: {model_display_name}")
    print("=" * 70)

    model.summary()

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS
    )

    model_path = MODELS_DIR / MODEL_NAMES[model_display_name]
    model.save(model_path)

    print(f"Модель сохранена: {model_path}")

    history_path = RESULTS_DIR / f"history_{MODEL_NAMES[model_display_name].replace('.keras', '.json')}"

    history_data = {
        "model": model_display_name,
        "epochs": EPOCHS,
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "history": {
            key: [float(value) for value in values]
            for key, values in history.history.items()
        }
    }

    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history_data, f, ensure_ascii=False, indent=4)

    print(f"История обучения сохранена: {history_path}")


def main():
    train_ds, val_ds = load_datasets()

    models_to_train = [
        ("Simple CNN", build_simple_cnn()),
        ("MobileNetV2", build_transfer_model("mobilenetv2", MobileNetV2)),
        ("ResNet50", build_transfer_model("resnet50", ResNet50)),
        ("EfficientNetB0", build_transfer_model("efficientnetb0", EfficientNetB0)),
        ("DenseNet121", build_transfer_model("densenet121", DenseNet121)),
    ]

    for model_display_name, model in models_to_train:
        train_model(model_display_name, model, train_ds, val_ds)

    print("\nВсе 5 моделей обучены и сохранены в папку models_clean.")


if __name__ == "__main__":
    main()