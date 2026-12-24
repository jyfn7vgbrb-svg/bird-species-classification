"""Evaluate the saved model on the test split."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, top_k_accuracy_score

from data import find_dataset_root, load_split


def evaluate(data_dir, model_dir="artifacts"):
    model_dir = Path(model_dir)
    model = tf.keras.models.load_model(model_dir / "bird_classifier.keras")
    class_names = json.loads((model_dir / "class_names.json").read_text(encoding="utf-8"))
    test_ds = load_split(find_dataset_root(data_dir), "test", class_names,
                         img_size=model.input_shape[1])

    probs = model.predict(test_ds, verbose=0)
    y_true = np.concatenate([labels.numpy() for _, labels in test_ds])
    y_pred = probs.argmax(axis=1)
    labels = list(range(len(class_names)))

    print(classification_report(y_true, y_pred, labels=labels, target_names=class_names,
                                zero_division=0))
    report = classification_report(y_true, y_pred, labels=labels, target_names=class_names,
                                   zero_division=0, output_dict=True)
    metrics = {
        "test_images": len(y_true),
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(report["macro avg"]["f1-score"]),
    }
    if len(class_names) > 3:
        metrics["top3_accuracy"] = float(top_k_accuracy_score(y_true, probs, k=3, labels=labels))
    (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))

    fig, ax = plt.subplots(figsize=(12, 11))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=labels, display_labels=class_names,
        xticks_rotation="vertical", cmap="Blues", colorbar=False, ax=ax,
    )
    fig.tight_layout()
    fig.savefig(model_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--model-dir", default="artifacts")
    evaluate(**vars(parser.parse_args()))
