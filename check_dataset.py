from pathlib import Path
import tensorflow as tf

PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "dataset"

TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "validation"
TEST_DIR = DATASET_DIR / "test"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32


def count_images(directory: Path):
    total = 0

    for class_dir in directory.iterdir():
        if class_dir.is_dir():
            count = len(list(class_dir.glob("*.png"))) + len(list(class_dir.glob("*.jpg"))) + len(list(class_dir.glob("*.jpeg")))
            print(f"{directory.name}/{class_dir.name}: {count}")
            total += count

    print(f"Итого в {directory.name}: {total}\n")


def main():
    print("Проверка количества изображений:\n")

    count_images(TRAIN_DIR)
    count_images(VAL_DIR)
    count_images(TEST_DIR)

    print("Проверка загрузки через TensorFlow:\n")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        VAL_DIR,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE
    )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE
    )

    print("\nКлассы:", train_ds.class_names)

    for images, labels in train_ds.take(1):
        print("Размер batch изображений:", images.shape)
        print("Размер batch меток:", labels.shape)
        print("Пример меток:", labels.numpy()[:10])

    print("\nДатасет успешно читается TensorFlow")


if __name__ == "__main__":
    main()