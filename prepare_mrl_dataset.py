from pathlib import Path
import shutil
import random

# Путь к скачанному датасету MRL Eyes
SOURCE_DIR = Path(r"C:\Users\Zero Lero\Downloads\mrlEyes_2018_01\mrlEyes_2018_01")

# Куда складываем подготовленные данные внутри проекта
PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "dataset" / "raw"

OPEN_DIR = OUTPUT_DIR / "Open_Eyes"
CLOSED_DIR = OUTPUT_DIR / "Closed_Eyes"

# Сколько изображений взять для каждого класса
# Можно поставить None, чтобы взять все, но для начала лучше 2000
LIMIT_PER_CLASS = 2000

# Для воспроизводимости
random.seed(42)


def get_eye_state_from_filename(file_path: Path):
    """
    В MRL Eyes Dataset состояние глаза закодировано в имени файла.

    Обычно имя имеет формат примерно:
    s0001_00001_0_0_0_0_0_01.png

    Один из числовых признаков отвечает за состояние глаза:
    0 — закрыт
    1 — открыт

    В распространённой структуре MRL Eyes это поле находится на позиции 4,
    если разбить имя файла через "_".
    """

    parts = file_path.stem.split("_")

    if len(parts) < 5:
        return None

    eye_state = parts[4]

    if eye_state == "0":
        return "Closed_Eyes"
    elif eye_state == "1":
        return "Open_Eyes"
    else:
        return None


def main():
    if not SOURCE_DIR.exists():
        print(f"Ошибка: исходная папка не найдена: {SOURCE_DIR}")
        return

    OPEN_DIR.mkdir(parents=True, exist_ok=True)
    CLOSED_DIR.mkdir(parents=True, exist_ok=True)

    images = list(SOURCE_DIR.rglob("*.png")) + list(SOURCE_DIR.rglob("*.jpg")) + list(SOURCE_DIR.rglob("*.jpeg"))

    print(f"Найдено изображений: {len(images)}")

    open_images = []
    closed_images = []

    for img_path in images:
        state = get_eye_state_from_filename(img_path)

        if state == "Open_Eyes":
            open_images.append(img_path)
        elif state == "Closed_Eyes":
            closed_images.append(img_path)

    print(f"Открытые глаза найдено: {len(open_images)}")
    print(f"Закрытые глаза найдено: {len(closed_images)}")

    if not open_images or not closed_images:
        print("Не удалось определить классы по именам файлов.")
        print("Проверь пример имени файла внутри папки s0001/s0002 и пришли скрин.")
        return

    random.shuffle(open_images)
    random.shuffle(closed_images)

    if LIMIT_PER_CLASS is not None:
        open_images = open_images[:LIMIT_PER_CLASS]
        closed_images = closed_images[:LIMIT_PER_CLASS]

    print(f"Будет скопировано Open_Eyes: {len(open_images)}")
    print(f"Будет скопировано Closed_Eyes: {len(closed_images)}")

    for i, img_path in enumerate(open_images):
        dst = OPEN_DIR / f"open_{i:05d}{img_path.suffix.lower()}"
        shutil.copy2(img_path, dst)

    for i, img_path in enumerate(closed_images):
        dst = CLOSED_DIR / f"closed_{i:05d}{img_path.suffix.lower()}"
        shutil.copy2(img_path, dst)

    print("Готово.")
    print(f"Данные сохранены в: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()