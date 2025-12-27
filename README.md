# Audio Scene Classification

[English] | [简体中文](README_zh.md)

This repository implements an **audio scene classification system** using
**Mel-Spectrogram features** and a **CNN-based architecture** built with PyTorch.

The project was developed as part of a deep learning coursework and is designed
with a strong emphasis on **clean architecture**, **reproducibility**, and
**modern Python tooling**.

---

## 🔍 Project Overview

- **Task**: Multi-class audio scene classification
- **Input**: Mel-Spectrograms extracted from raw audio
- **Model**: 2D CNN with asymmetric pooling along the frequency axis
- **Framework**: PyTorch
- **Parameter Budget**: ≤ 5M trainable parameters

The model progressively extracts local time–frequency patterns and aggregates
them into a fixed-length embedding for classification.

---

## 🧠 Model Architecture

- 4 convolutional blocks (Conv2D + BatchNorm + ReLU)
- Asymmetric max-pooling (pooling primarily along the frequency axis)
- Adaptive global average pooling
- Lightweight fully connected classifier with dropout

This design preserves temporal resolution while reducing spectral redundancy,
which is particularly effective for audio scene recognition.

---

## 📂 Project Structure

```text
.
├── dataset/               # Original audio dataset
├── README.md              # English documentation
├── README_zh.md           # Chinese documentation
├── audio_dataset.py       # Dataset loading and feature extraction
├── models.py              # Model definitions
├── function_test.py       # Utility and sanity-check scripts
├── main.ipynb             # Training and evaluation notebook
├── pyproject.toml         # Project metadata and dependencies
├── uv.lock                # Locked dependency versions (uv)
```

## ⚙️ Environment Setup (Recommended)

This project uses uv, a fast and modern Python package manager, for
dependency management and Python version control.

1. Install uv
```bash
pip install uv
```

2. Create environment and install dependencies
```bash
uv sync
```


This will automatically create a virtual environment and install all required
packages based on pyproject.toml and uv.lock.

## 🚀 Training & Evaluation

Model training and evaluation are demonstrated in:
```text
main.ipynb
```

The notebook includes:

- Dataset loading

- Model initialization

- Training loop

- Validation and inference

## 💾 Model Checkpoints

Trained model weights (.pth files) are not included in this repository.
You may train the model locally and save checkpoints as needed.

## 📌 Notes

- Please refer to ```dataset/small_set_complete/meta.txt``` for dataset information.

- The code is written for educational and research purposes.

- The project follows best practices for open-source Python projects.

## 📜 License

This project is released under the MIT License.
