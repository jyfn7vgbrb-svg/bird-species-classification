"""End-to-end check on tiny generated images (no download needed)."""
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data import find_dataset_root, get_class_names
from evaluate import evaluate
from model import build_model, unfreeze_top
from predict import predict
from train import train

SPECIES = ["ALBATROSS", "BLUE JAY", "CARDINAL", "DOVE"]


@pytest.fixture
def data_dir(tmp_path):
    rng = np.random.default_rng(0)
    for split, count in {"train": 4, "valid": 2, "test": 2}.items():
        for name in SPECIES:
            folder = tmp_path / "data" / "birds" / split / name
            folder.mkdir(parents=True)
            for i in range(count):
                pixels = rng.integers(0, 256, (96, 96, 3), dtype=np.uint8)
                Image.fromarray(pixels).save(folder / f"{i}.jpg")
    return tmp_path / "data"


def test_dataset_is_found_in_nested_folder(data_dir):
    root = find_dataset_root(data_dir)
    assert root.name == "birds"
    assert get_class_names(root) == SPECIES


def test_mismatched_classes_raise_error(data_dir):
    root = find_dataset_root(data_dir)
    (root / "test" / "DOVE").rename(root / "test" / "DUCK")
    with pytest.raises(ValueError, match="DUCK"):
        get_class_names(root)


def test_batchnorm_stays_frozen():
    _, base = build_model(4, img_size=96, weights=None)
    unfreeze_top(base)
    trainable = [layer for layer in base.layers if layer.trainable and layer.weights]
    assert trainable
    assert not any("BatchNormalization" in type(layer).__name__ for layer in trainable)


def test_train_evaluate_predict(data_dir, tmp_path):
    out = tmp_path / "artifacts"
    train(data_dir, out, head_epochs=1, fine_tune_epochs=1, batch_size=4, img_size=96, weights=None)
    metrics = evaluate(data_dir, out)
    assert metrics["test_images"] == 8
    assert (out / "confusion_matrix.png").exists()

    source = data_dir / "birds" / "test" / "DOVE"
    result = predict(source, out, top=3, out=tmp_path / "predictions.csv")
    assert len(result) == 6
    assert set(result["species"]) <= set(SPECIES)
