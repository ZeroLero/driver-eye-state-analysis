from pathlib import Path
import json
import os
import time

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


PROJECT_DIR = Path(__file__).resolve().parent

TEST_DIR = PROJECT_DIR / "dataset" / "test"
MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

MODEL_FILES = {
    "Simple CNN": "simple_cnn_clean.keras",
    "MobileNetV2": "mobilenetv2_clean.keras",
    "ResNet50": "resnet50_clean.keras",
    "EfficientNetB0": "efficientnetb0_clean.keras",
    "DenseNet121": "densenet121_clean.keras",
}


def get_model_size_mb(model_path: Path) -> float:
    size_bytes = os.path.getsize(model_path)
    return round(size_bytes / (1024 * 1024), 2)


def load_test_dataset():
    test_ds = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary",
        shuffle=False
    )

    class_names = test_ds.class_names

    print("Классы:", class_names)
    print("Обычно: 0 = Closed_Eyes, 1 = Open_Eyes")

    return test_ds, class_names


def collect_true_labels(test_ds):
    y_true = []

    for _, labels in test_ds:
        y_true.extend(labels.numpy().astype(int).flatten())

    return np.array(y_true)


def evaluate_model(model_name: str, model_path: Path, test_ds, y_true, class_names):
    print("\n" + "=" * 70)
    print(f"Оценка модели: {model_name}")
    print(f"Файл модели: {model_path}")
    print("=" * 70)

    model = tf.keras.models.load_model(model_path)

    # Прогрев модели
    for images, _ in test_ds.take(1):
        _ = model.predict(images, verbose=0)

    start_time = time.time()
    y_prob = model.predict(test_ds, verbose=0)
    end_time = time.time()

    y_prob = y_prob.flatten()
    y_pred = (y_prob >= 0.5).astype(int)

    total_time = end_time - start_time
    avg_inference_time_ms = round((total_time / len(y_true)) * 1000, 3)

    accuracy = round(accuracy_score(y_true, y_pred), 4)
    precision = round(precision_score(y_true, y_pred, zero_division=0), 4)
    recall = round(recall_score(y_true, y_pred, zero_division=0), 4)
    f1 = round(f1_score(y_true, y_pred, zero_division=0), 4)

    cm = confusion_matrix(y_true, y_pred).tolist()

    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    report_text = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        zero_division=0
    )

    size_mb = get_model_size_mb(model_path)

    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1-score:", f1)
    print("Confusion matrix:", cm)
    print("Среднее время инференса, мс:", avg_inference_time_ms)
    print("Размер модели, МБ:", size_mb)
    print("\nClassification report:")
    print(report_text)

    result = {
        "model": model_name,
        "architecture_type": get_architecture_type(model_name),
        "input_image_size": f"{IMAGE_SIZE[0]}x{IMAGE_SIZE[1]}",
        "epochs": 3,
        "batch_size": BATCH_SIZE,
        "accuracy": accuracy,
        "precision_positive_class_Open_Eyes": precision,
        "recall_positive_class_Open_Eyes": recall,
        "f1_score_positive_class_Open_Eyes": f1,
        "confusion_matrix": cm,
        "classification_report": report_dict,
        "avg_inference_time_ms": avg_inference_time_ms,
        "model_size_mb": size_mb,
        "main_errors": analyze_errors(cm)
    }

    return result


def get_architecture_type(model_name: str) -> str:
    if model_name == "Simple CNN":
        return "Базовая сверточная нейронная сеть, обученная с нуля"
    else:
        return "Transfer learning, предобученная CNN-архитектура ImageNet"


def analyze_errors(cm):
    """
    Для порядка классов:
    0 = Closed_Eyes
    1 = Open_Eyes

    Матрица:
    [[TN, FP],
     [FN, TP]]

    TN: закрытые глаза верно определены как закрытые
    FP: закрытые глаза ошибочно определены как открытые
    FN: открытые глаза ошибочно определены как закрытые
    TP: открытые глаза верно определены как открытые
    """

    closed_as_open = cm[0][1]
    open_as_closed = cm[1][0]

    return {
        "closed_eyes_predicted_as_open": int(closed_as_open),
        "open_eyes_predicted_as_closed": int(open_as_closed)
    }


def save_results(results):
    json_path = RESULTS_DIR / "metrics.json"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

    excel_rows = []

    for item in results:
        cm = item["confusion_matrix"]
        report = item["classification_report"]

        closed_precision = round(report["Closed_Eyes"]["precision"], 4)
        closed_recall = round(report["Closed_Eyes"]["recall"], 4)
        closed_f1 = round(report["Closed_Eyes"]["f1-score"], 4)

        open_precision = round(report["Open_Eyes"]["precision"], 4)
        open_recall = round(report["Open_Eyes"]["recall"], 4)
        open_f1 = round(report["Open_Eyes"]["f1-score"], 4)

        excel_rows.append({
            "Архитектура": item["model"],
            "Тип архитектуры": item["architecture_type"],
            "Размер входного изображения": item["input_image_size"],
            "Эпохи": item["epochs"],
            "Batch size": item["batch_size"],
            "Accuracy": item["accuracy"],

            "Precision Closed_Eyes": closed_precision,
            "Recall Closed_Eyes": closed_recall,
            "F1 Closed_Eyes": closed_f1,

            "Precision Open_Eyes": open_precision,
            "Recall Open_Eyes": open_recall,
            "F1 Open_Eyes": open_f1,

            "Confusion Matrix": str(cm),
            "Closed ошибочно как Open": item["main_errors"]["closed_eyes_predicted_as_open"],
            "Open ошибочно как Closed": item["main_errors"]["open_eyes_predicted_as_closed"],

            "Среднее время инференса, мс": item["avg_inference_time_ms"],
            "Размер модели, МБ": item["model_size_mb"],
        })

    df = pd.DataFrame(excel_rows)

    excel_path = RESULTS_DIR / "comparison.xlsx"
    df.to_excel(excel_path, index=False)

    best_by_f1_closed = df.sort_values(
        by=["F1 Closed_Eyes", "Accuracy"],
        ascending=False
    ).iloc[0]

    best_json_path = RESULTS_DIR / "best_model.json"

    best_model_info = {
        "best_model": best_by_f1_closed["Архитектура"],
        "reason": "Выбрана модель с наилучшим F1-score для класса Closed_Eyes и высокой общей accuracy.",
        "f1_closed_eyes": float(best_by_f1_closed["F1 Closed_Eyes"]),
        "accuracy": float(best_by_f1_closed["Accuracy"]),
        "model_file": MODEL_FILES[best_by_f1_closed["Архитектура"]]
    }

    with open(best_json_path, "w", encoding="utf-8") as f:
        json.dump(best_model_info, f, ensure_ascii=False, indent=4)

    print("\nОценка завершена.")
    print(f"JSON сохранён: {json_path}")
    print(f"Excel сохранён: {excel_path}")
    print(f"Лучшая модель сохранена: {best_json_path}")

    print("\nИтоговая таблица:")
    print(df)

    print("\nЛучшая модель:")
    print(best_model_info)


def main():
    test_ds, class_names = load_test_dataset()
    y_true = collect_true_labels(test_ds)

    results = []

    for model_name, file_name in MODEL_FILES.items():
        model_path = MODELS_DIR / file_name

        if not model_path.exists():
            print(f"Модель не найдена: {model_path}")
            continue

        result = evaluate_model(
            model_name=model_name,
            model_path=model_path,
            test_ds=test_ds,
            y_true=y_true,
            class_names=class_names
        )

        results.append(result)

    if not results:
        print("Не удалось оценить модели. Проверь папку models_clean.")
        return

    save_results(results)


if __name__ == "__main__":
    main()