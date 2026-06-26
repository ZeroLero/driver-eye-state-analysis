from pathlib import Path
import shutil
import random

PROJECT_DIR = Path(__file__).resolve().parent

RAW_DIR = PROJECT_DIR / "dataset" / "raw"
DATASET_DIR = PROJECT_DIR / "dataset"

TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "validation"
TEST_DIR = DATASET_DIR / "test"

CLASSES = ["Open_Eyes", "Closed_Eyes"]

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

random.seed(42)


def clear_dir(path: Path):
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def copy_files(files, target_dir: Path):
    target_dir.mkdir(parents=True, exist_ok=True)

    for file_path in files:
        shutil.copy2(file_path, target_dir / file_path.name)


def main():
    if not RAW_DIR.exists():
        print(f"Ошибка: папка с исходными данными не найдена: {RAW_DIR}")
        return

    clear_dir(TRAIN_DIR)
    clear_dir(VAL_DIR)
    clear_dir(TEST_DIR)

    total_train = 0
    total_val = 0
    total_test = 0

    for class_name in CLASSES:
        class_dir = RAW_DIR / class_name

        if not class_dir.exists():
            print(f"Ошибка: папка класса не найдена: {class_dir}")
            return

        files = []
        for ext in ["*.png", "*.jpg", "*.jpeg"]:
            files.extend(class_dir.glob(ext))

        random.shuffle(files)

        total = len(files)
        train_count = int(total * TRAIN_RATIO)
        val_count = int(total * VAL_RATIO)

        train_files = files[:train_count]
        val_files = files[train_count:train_count + val_count]
        test_files = files[train_count + val_count:]

        copy_files(train_files, TRAIN_DIR / class_name)
        copy_files(val_files, VAL_DIR / class_name)
        copy_files(test_files, TEST_DIR / class_name)

        total_train += len(train_files)
        total_val += len(val_files)
        total_test += len(test_files)

        print(f"\nКласс: {class_name}")
        print(f"Всего: {total}")
        print(f"Train: {len(train_files)}")
        print(f"Validation: {len(val_files)}")
        print(f"Test: {len(test_files)}")

    print("\nРазбиение завершено.")
    print(f"Всего train: {total_train}")
    print(f"Всего validation: {total_val}")
    print(f"Всего test: {total_test}")


if __name__ == "__main__":
    main()