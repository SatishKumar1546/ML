from __future__ import annotations

import argparse
from pathlib import Path

from tensorflow import keras


def build_model() -> keras.Model:
    return keras.Sequential(
        [
            keras.Input(shape=(28, 28, 1)),
            keras.layers.Rescaling(1.0 / 255),
            keras.layers.RandomRotation(0.05),
            keras.layers.RandomTranslation(0.08, 0.08),
            keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
            keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
            keras.layers.MaxPooling2D(),
            keras.layers.Dropout(0.25),
            keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
            keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
            keras.layers.MaxPooling2D(),
            keras.layers.Dropout(0.25),
            keras.layers.Flatten(),
            keras.layers.Dense(128, activation="relu"),
            keras.layers.Dropout(0.4),
            keras.layers.Dense(10, activation="softmax"),
        ],
        name="mnist_digit_classifier",
    )


def train(epochs: int, output: Path) -> None:
    (train_images, train_labels), (test_images, test_labels) = (
        keras.datasets.mnist.load_data()
    )
    train_images = train_images[..., None]
    test_images = test_images[..., None]

    model = build_model()
    model.compile(
        optimizer=keras.optimizers.Adam(),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=3, restore_best_weights=True
        )
    ]
    model.fit(
        train_images,
        train_labels,
        batch_size=128,
        epochs=epochs,
        validation_split=0.1,
        callbacks=callbacks,
    )
    loss, accuracy = model.evaluate(test_images, test_labels, verbose=0)

    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(output)
    print(f"Test loss: {loss:.4f}")
    print(f"Test accuracy: {accuracy:.4%}")
    print(f"Saved model: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the MNIST digit classifier.")
    parser.add_argument("--epochs", type=int, default=10, help="Maximum training epochs.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent / "models" / "digit_classifier.keras",
        help="Path for the trained Keras model.",
    )
    arguments = parser.parse_args()
    if arguments.epochs < 1:
        parser.error("--epochs must be at least 1")
    train(arguments.epochs, arguments.output)
