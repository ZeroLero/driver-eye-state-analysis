from pathlib import Path
import json
import time
from datetime import datetime

import cv2
import numpy as np
import tensorflow as tf


PROJECT_DIR = Path(__file__).resolve().parent

# Лучшая модель по результатам compare_models.py
MODEL_PATH = PROJECT_DIR / "models" / "mobilenetv2_clean.keras"

TEST_IMAGES_DIR = PROJECT_DIR / "test_images"
RESULTS_DIR = PROJECT_DIR / "results"
HISTORY_PATH = RESULTS_DIR / "app_history.json"

IMAGE_SIZE = (224, 224)

# TensorFlow определил классы так:
# 0 = Closed_Eyes
# 1 = Open_Eyes
CLASS_NAMES = ["Closed_Eyes", "Open_Eyes"]

THRESHOLD = 0.5

# Через сколько секунд закрытых глаз выводить предупреждение
SLEEP_WARNING_SECONDS = 3


def load_history():
    if HISTORY_PATH.exists():
        with open(HISTORY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)

    return []


def save_history(history):
    RESULTS_DIR.mkdir(exist_ok=True)

    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=4)


def preprocess_image(image_path: Path):
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Could not open image: {image_path}")

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_resized = cv2.resize(image_rgb, IMAGE_SIZE)

    input_data = np.expand_dims(image_resized, axis=0)

    return image, input_data


def predict_eye_state(model, image_path: Path):
    original_image, input_data = preprocess_image(image_path)

    start_time = time.time()
    probability_open = float(model.predict(input_data, verbose=0)[0][0])
    inference_time_ms = round((time.time() - start_time) * 1000, 3)

    if probability_open >= THRESHOLD:
        predicted_class = "Open_Eyes"
        confidence = probability_open
    else:
        predicted_class = "Closed_Eyes"
        confidence = 1 - probability_open

    return {
        "image": original_image,
        "image_path": str(image_path),
        "predicted_class": predicted_class,
        "confidence": round(confidence, 4),
        "probability_open": round(probability_open, 4),
        "inference_time_ms": inference_time_ms
    }


def draw_result_on_image(image, predicted_class, confidence, inference_time_ms, warning):
    # Фиксированный размер окна для демонстрации
    DISPLAY_WIDTH = 900
    DISPLAY_HEIGHT = 500

    # Увеличиваем/уменьшаем изображение под размер окна
    display_image = cv2.resize(image, (DISPLAY_WIDTH, DISPLAY_HEIGHT))

    text_1 = f"{predicted_class} | confidence: {confidence}"
    text_2 = f"inference: {inference_time_ms} ms"
    text_3 = warning

    # Полупрозрачная тёмная подложка под текст
    overlay = display_image.copy()
    cv2.rectangle(overlay, (0, 0), (DISPLAY_WIDTH, 135), (0, 0, 0), -1)
    display_image = cv2.addWeighted(overlay, 0.45, display_image, 0.55, 0)

    cv2.putText(
        display_image,
        text_1,
        (25, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0),
        2
    )

    cv2.putText(
        display_image,
        text_2,
        (25, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 0),
        2
    )

    cv2.putText(
        display_image,
        text_3,
        (25, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (0, 0, 255),
        2
    )

    return display_image


def main():
    if not MODEL_PATH.exists():
        print(f"Model not found: {MODEL_PATH}")
        return

    TEST_IMAGES_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    image_files = []
    for ext in ["*.png", "*.jpg", "*.jpeg"]:
        image_files.extend(TEST_IMAGES_DIR.glob(ext))

    if not image_files:
        print(f"No images found in: {TEST_IMAGES_DIR}")
        print("Copy several images from dataset/test/Open_Eyes and dataset/test/Closed_Eyes.")
        return

    print(f"Loading model: {MODEL_PATH}")
    model = tf.keras.models.load_model(MODEL_PATH)

    history = load_history()

    closed_start_time = None

    for image_path in image_files:
        result = predict_eye_state(model, image_path)

        predicted_class = result["predicted_class"]
        confidence = result["confidence"]
        inference_time_ms = result["inference_time_ms"]

        if predicted_class == "Closed_Eyes":
            if closed_start_time is None:
                closed_start_time = time.time()

            closed_duration = time.time() - closed_start_time

            if closed_duration >= SLEEP_WARNING_SECONDS:
                warning = "WARNING: driver may be asleep!"
            else:
                warning = "Eyes closed, timer is running."
        else:
            closed_start_time = None
            closed_duration = 0
            warning = "Eyes are open."

        record = {
            "datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "image_path": result["image_path"],
            "predicted_class": predicted_class,
            "confidence": confidence,
            "probability_open": result["probability_open"],
            "inference_time_ms": inference_time_ms,
            "closed_duration_seconds": round(closed_duration, 3),
            "warning": warning
        }

        history.append(record)

        print("\nImage:", image_path.name)
        print("Class:", predicted_class)
        print("Confidence:", confidence)
        print("Probability Open_Eyes:", result["probability_open"])
        print("Inference time, ms:", inference_time_ms)
        print("Closed duration, sec:", round(closed_duration, 3))
        print("Status:", warning)

        image = result["image"]

        image = draw_result_on_image(
            image=image,
            predicted_class=predicted_class,
            confidence=confidence,
            inference_time_ms=inference_time_ms,
            warning=warning
        )

        cv2.imshow("Driver Eye State Analysis", image)

        print("Press any key for next image or Esc to exit.")

        # 0 означает ждать нажатия клавиши бесконечно
        key = cv2.waitKey(0)

        # Esc = 27
        if key == 27:
            break

    save_history(history)

    print(f"\nHistory saved: {HISTORY_PATH}")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()