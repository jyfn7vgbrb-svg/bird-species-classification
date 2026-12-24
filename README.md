<div align="center">

<img src="assets/banner.svg" alt="Illustration: three birds on a branch next to species confidence bars" width="100%">

# 🐦 Bird Species Classification with MobileNetV2

**Recognizing 20 bird species in photos with transfer learning**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?logo=kaggle&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

</div>

---

## 📌 Overview

An ImageNet-pretrained **MobileNetV2** is adapted to classify bird photos, using the Kaggle
[Birds 20 Species](https://www.kaggle.com/datasets/umairshahpirzada/birds-20-species-image-classification) dataset.

1. **Explore** the classes and sample images
2. **Train the head**: MobileNetV2 is frozen, only the new classifier learns
3. **Fine-tune** the top 40 layers with a small learning rate, keeping BatchNorm frozen
4. **Evaluate** on the test split: accuracy, macro F1, top-3 accuracy, confusion matrix
5. **Predict** the species of new photos

## 📂 Dataset

| Split | Images |
|-------|--------|
| `train` | 3,208 |
| `valid` | 100 (5 per species) |
| `test` | 100 (5 per species) |

Each split has one folder per species. The dataset itself is not stored in this repository.

## 🗂 Project structure

```
bird-species-classification/
├── notebooks/
│   └── bird_species_classification.ipynb   # full pipeline for Kaggle
├── assets/
│   └── banner.svg
├── src/
│   ├── data.py                             # find the dataset, build tf.data pipelines
│   ├── model.py                            # MobileNetV2 + classification head
│   ├── train.py                            # two-stage training
│   ├── evaluate.py                         # test metrics + confusion matrix
│   └── predict.py                          # top-3 species for new photos
├── tests/
│   └── test_pipeline.py
├── requirements.txt
├── LICENSE
└── README.md
```

## 🚀 Quick start

### Option 1: Kaggle
Import `notebooks/bird_species_classification.ipynb` on Kaggle, add the dataset
`umairshahpirzada/birds-20-species-image-classification`, turn on **GPU** and **Internet**, and run all cells.

### Option 2: Local
```bash
git clone https://github.com/jyfn7vgbrb-svg/bird-species-classification.git
cd bird-species-classification
pip install -r requirements.txt

# download the dataset from Kaggle and unzip it into ./data
python src/train.py --data-dir data
python src/evaluate.py --data-dir data
python src/predict.py --source path/to/images
```

Run the tests with `python -m pytest`.

## 📊 Results

Results of the Kaggle notebook on the test split of 100 images (5 per species):

| Metric | Value |
|--------|-------|
| Accuracy | **0.99** |
| Macro F1 | **0.99** |
| Top-3 accuracy | **1.00** |

99 of 100 photos were classified correctly. The only mistake was an Abbott's booby predicted as an albatross,
and the correct species was still among the top 3 guesses.

When running locally, `evaluate.py` saves the metrics to `artifacts/metrics.json` and the confusion matrix to
`artifacts/confusion_matrix.png`.

## ⚠️ Limitations

- The model always answers with one of the 20 species, even for other birds or photos without a bird.
- The test split has only 100 images, so one photo changes the accuracy by a full percentage point.

## 🛠 Tech stack

Python · TensorFlow / Keras · scikit-learn · Pandas · Matplotlib

## 👤 Author

**Erik Hovhannisyan** · [GitHub](https://github.com/jyfn7vgbrb-svg)

## 📄 License

The code is licensed under the [MIT License](LICENSE).
