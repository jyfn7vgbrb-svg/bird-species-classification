"""Train the classifier in two stages: new head first, then fine-tuning."""
import argparse
import json
from pathlib import Path

import pandas as pd
import tensorflow as tf

from data import IMG_SIZE, find_dataset_root, get_class_names, load_split
from model import build_model, compile_model, unfreeze_top


def callbacks(model_path, best_loss=None):
    return [
        # best_loss stops fine-tuning from overwriting a better stage 1 model
        tf.keras.callbacks.ModelCheckpoint(
            model_path, monitor="val_loss", save_best_only=True, initial_value_threshold=best_loss
        ),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
    ]


def train(data_dir, out_dir="artifacts", head_epochs=10, fine_tune_epochs=15,
          batch_size=32, img_size=IMG_SIZE, weights="imagenet"):
    tf.keras.utils.set_random_seed(42)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = str(out_dir / "bird_classifier.keras")

    root = find_dataset_root(data_dir)
    class_names = get_class_names(root)
    (out_dir / "class_names.json").write_text(json.dumps(class_names, indent=2), encoding="utf-8")
    train_ds = load_split(root, "train", class_names, batch_size, img_size)
    valid_ds = load_split(root, "valid", class_names, batch_size, img_size)

    print("\nStage 1: training the new classification head")
    model, base = build_model(len(class_names), img_size, weights)
    compile_model(model, 1e-3)
    head = model.fit(train_ds, validation_data=valid_ds, epochs=head_epochs,
                     callbacks=callbacks(model_path))
    best_loss = min(head.history["val_loss"])

    print("\nStage 2: fine-tuning the top layers of MobileNetV2")
    unfreeze_top(base)
    compile_model(model, 1e-5)
    tuned = model.fit(train_ds, validation_data=valid_ds, epochs=fine_tune_epochs,
                      callbacks=callbacks(model_path, best_loss))

    history = pd.concat(
        [pd.DataFrame(head.history).assign(stage="head"),
         pd.DataFrame(tuned.history).assign(stage="fine_tune")],
        ignore_index=True,
    )
    history.to_csv(out_dir / "history.csv", index_label="epoch")
    print(f"\nBest model saved to {model_path}")
    return model_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", default="artifacts")
    parser.add_argument("--head-epochs", type=int, default=10)
    parser.add_argument("--fine-tune-epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    train(**vars(args))
