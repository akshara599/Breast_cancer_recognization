# Breast Cancer Prediction using ANN

This project uses an Artificial Neural Network (ANN) built with PyTorch to predict whether a breast tumor is benign or malignant.

## Technologies Used

* Python
* Pandas
* PyTorch
* scikit-learn

## Features

* Data preprocessing
* Feature scaling
* ANN model training
* Binary classification
* Accuracy evaluation

## Deep Learning Concepts Used

* Tensors
* Forward propagation
* Backpropagation
* BCELoss
* Adam optimizer

## Dataset

The dataset is loaded directly from an online CSV file.

## Model Architecture

```python
nn.Sequential(
    nn.Linear(30, 16),
    nn.ReLU(),

    nn.Linear(16, 8),
    nn.ReLU(),

    nn.Linear(8, 1),
    nn.Sigmoid()
)
```

## How to Run

```bash
python main.py
```

## Output Example

```text
Epoch [10/100], Loss: 0.4213
Epoch [20/100], Loss: 0.2871

Accuracy: 96.49%
```

## Author

Akshara Kaushik
