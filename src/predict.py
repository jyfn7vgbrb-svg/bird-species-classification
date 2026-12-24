"""Predict the species for one image or a folder of images."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

EXTENSIONS = {".jpg", ".jpeg", ".png"}


def predict(source, model_dir="artifacts", top=3, out="predictions.csv"):
    source, model_dir = Path(source), Path(model_dir)
    files = [source] if source.is_file() else sorted(
        p for p in source.rglob("*") if p.suffix.lower() in EXTENSIONS
    )
    if not files:
        raise FileNotFoundError(f"No images found in {source}")

    model = tf.keras.models.load_model(model_dir / "bird_classifier.keras")
    class_names = json.loads((model_dir / "class_names.json").read_text(encoding="utf-8"))
    size = model.input_shape[1:3]

    rows = []
    for file in files:
        image = tf.keras.utils.load_img(file, target_size=size, interpolation="bilinear")
        batch = np.expand_dims(tf.keras.utils.img_to_array(image), 0)
        probs = model.predict(batch, verbose=0)[0]
        for rank, idx in enumerate(probs.argsort()[::-1][:top], start=1):
            rows.append({"file": str(file), "rank": rank, "species": class_names[idx],
                         "confidence": round(float(probs[idx]), 4)})

    result = pd.DataFrame(rows)
    result.to_csv(out, index=False)
    print(result.to_string(index=False))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="image file or folder")
    parser.add_argument("--model-dir", default="artifacts")
    parser.add_argument("--top", type=int, default=3)
    parser.add_argument("--out", default="predictions.csv")
    predict(**vars(parser.parse_args()))
