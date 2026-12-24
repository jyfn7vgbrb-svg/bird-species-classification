"""Locate the dataset and build tf.data pipelines."""
from pathlib import Path

import tensorflow as tf

SPLITS = ("train", "valid", "test")
IMG_SIZE = 224


def find_dataset_root(data_dir):
    """Return the folder that directly contains train/, valid/ and test/."""
    data_dir = Path(data_dir)
    candidates = [data_dir] + sorted(p.parent for p in data_dir.rglob("train") if p.is_dir())
    for folder in candidates:
        if all((folder / split).is_dir() for split in SPLITS):
            return folder
    raise FileNotFoundError(f"No folder with train/, valid/ and test/ found inside {data_dir}")


def get_class_names(root):
    """Return the sorted species names and check that every split has the same ones."""
    names = {s: sorted(p.name for p in (Path(root) / s).iterdir() if p.is_dir()) for s in SPLITS}
    for split in ("valid", "test"):
        if names[split] != names["train"]:
            diff = sorted(set(names[split]) ^ set(names["train"]))
            raise ValueError(f"Class folders differ between train and {split}: {diff}")
    return names["train"]


def load_split(root, split, class_names, batch_size=32, img_size=IMG_SIZE):
    """Load one split. Only the training images are shuffled."""
    dataset = tf.keras.utils.image_dataset_from_directory(
        Path(root) / split,
        class_names=class_names,
        label_mode="int",
        image_size=(img_size, img_size),
        batch_size=batch_size,
        shuffle=split == "train",
        seed=42,
    )
    return dataset.prefetch(tf.data.AUTOTUNE)
