# Neural Network from Scratch (NumPy vs. PyTorch)

A from-scratch implementation of a Multi-Layer Perceptron (MLP) in **NumPy** for handwritten digit classification on the **MNIST** dataset, benchmarked against an equivalent **PyTorch** implementation.

## Overview

The goal of this project is to understand the core mechanics of deep learning—forward propagation, backpropagation, mini-batch gradient descent, and cross-entropy loss—by building a neural network without high-level frameworks, then comparing its performance and training dynamics with PyTorch.

### Key Features
* **Custom MNIST Data Loader** (`ReadingMnist.py`) parsing raw `.idx*-ubyte` binary files.
* **NumPy MLP** (`Neural_Network_from_Scratch.py`) with manual forward pass, backpropagation, and mini-batch SGD.
* **PyTorch Benchmark** (`Neural_Network_Pytorch.py`) implementing the same architecture for side-by-side comparison.
* **Interactive Analysis** (`main.ipynb`) covering class distribution, image visualization, training curves, and test evaluation.

---

## Project Structure

```text
Project_Neural_Network/
├── data/                              # MNIST raw files (ignored by Git)
├── src/
│   ├── main.ipynb                     # Exploration, training, and evaluation
│   ├── Neural_Network_from_Scratch.py # NumPy MLP implementation
│   ├── Neural_Network_Pytorch.py      # PyTorch MLP implementation
│   └── ReadingMnist.py                # Binary MNIST loader
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Architecture & Hyperparameters

* **Input Layer:** 784 units (flattened $28 \times 28$ grayscale images, normalized to $[0, 1]$)
* **Hidden Layer:** 128 units
* **Output Layer:** 10 units (digits 0–9)
* **Loss Function:** Cross-Entropy Loss
* **Optimizer:** Mini-batch SGD (`batch_size = 32`, `learning_rate = 0.01`, `epochs = 50`)

---

## Results

| Implementation | Test Accuracy | Training Time (50 epochs) |
| :--- | :---: | :---: |
| **NumPy (From Scratch)** | `[97.55]%` | `[13.32]s` |
| **PyTorch** | `[97.6]%` | `[21.05]s` |

---

## Getting Started

### 1. Clone the repository
```bash
git clone [https://github.com/MathieuEnsenat/Project_Neural_Network.git](https://github.com/MathieuEnsenat/Project_Neural_Network.git)
cd Project_Neural_Network
```

### 2. Set up the virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Download the MNIST dataset
Download the four MNIST binary files and place them inside a `data/` folder at the root of the project:
* `train-images.idx3-ubyte`
* `train-labels.idx1-ubyte`
* `t10k-images.idx3-ubyte`
* `t10k-labels.idx1-ubyte`

### 4. Run the notebook
Open `src/main.ipynb` in VS Code or Jupyter, select the `.venv` kernel, and run all cells.