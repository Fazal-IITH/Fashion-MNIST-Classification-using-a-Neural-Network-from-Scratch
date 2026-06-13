# Fashion-MNIST Classification using a Neural Network from Scratch

This project implements a fully configurable feedforward neural network from scratch using only NumPy for multi-class image classification on the Fashion-MNIST dataset.

The primary goal of this project was to gain a deeper understanding of the mathematical foundations of deep learning by manually implementing every major component of the neural network training pipeline without relying on high-level deep learning frameworks such as TensorFlow or PyTorch.

---

# Features

* Fully connected neural network implemented entirely using NumPy
* Configurable neural network architecture

  * Flexible number of hidden layers
  * Flexible number of neurons per hidden layer
* Vectorized forward propagation
* Vectorized backpropagation
* Mini-batch gradient descent
* Multiple activation functions:

  * Sigmoid
  * Tanh
  * ReLU
  * Softmax
* Multiple optimization algorithms:

  * Stochastic Gradient Descent (SGD)
  * Momentum
  * Nesterov Accelerated Gradient (NAG)
  * RMSProp
  * Adam
* Xavier and He weight initialization
* Gradient clipping for numerical stability
* Hyperparameter tuning using Weights & Biases Sweeps
* Training, validation, and test evaluation
* Experiment tracking and visualization using Weights & Biases

---

# Dataset

The model is trained and evaluated on the Fashion-MNIST dataset, consisting of 60,000 grayscale 28×28 images across 10 clothing categories.

The dataset is loaded using the Keras Datasets API.

---

# Project Structure

```text
fashion-mnist-custom-neural-network/
│
├── main.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── src/
│   ├── data.py
│   ├── model.py
│   ├── optimizers.py
│   ├── activations.py
│   ├── utils.py
│   ├── train.py
│   └── sweep.py
│
├── images/
│   ├── training_curves.png
│   ├── validation_accuracies.png
│   └── sweep_results.png
│
└── outputs/
    └── best_results.txt
```

---

# Installation

Clone the repository:

```bash
git clone <repository-link>
cd <repository-name>
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

---

# Usage

Train the model using:

```bash
python main.py
```

To run hyperparameter sweeps using Weights & Biases:

```bash
python -m src.sweep
```

---

# Neural Network Pipeline

The training pipeline implemented in this project includes:

1. Data preprocessing and normalization
2. One-hot encoding
3. Mini-batch generation
4. Weight initialization
5. Forward propagation
6. Cross-entropy loss computation
7. Backpropagation
8. Gradient clipping
9. Parameter optimization
10. Validation and test evaluation
11. Hyperparameter tuning using Weights & Biases Sweeps

---

# Optimization Algorithms Implemented

| Optimizer | Description                                           |
| --------- | ----------------------------------------------------- |
| SGD       | Vanilla stochastic gradient descent                   |
| Momentum  | Accelerates convergence using velocity updates        |
| NAG       | Nesterov Accelerated Gradient with look-ahead updates |
| RMSProp   | Adaptive learning rate optimization                   |
| Adam      | Momentum + adaptive gradient optimization             |

---

# Hyperparameter Sweeps

Hyperparameter tuning was performed using Weights & Biases Sweeps with random search across multiple configurations, including:

* Number of hidden layers
* Hidden layer size
* Learning rate
* Batch size
* Activation functions
* Weight initialization strategies
* Optimization algorithms

---

# Results

The best-performing configuration achieved approximately:

* **94.4% Training Accuracy**
* **88.5% Validation Accuracy**
* **88.6% Test Accuracy**

Best configuration:

* Optimizer: Adam
* Activation: ReLU
* Initialization: He
* Hidden Layers: 3
* Architecture: [512, 256, 128]
* Learning Rate: 1e-3

The project demonstrates stable convergence across multiple architectures and optimization strategies while highlighting the impact of initialization methods, activation functions, and optimizers on training dynamics.

---

# Weights & Biases Dashboard

Experiment tracking, hyperparameter sweeps, and training visualizations are available on Weights & Biases:

https://wandb.ai/mohammed_fazal_ur_rahman-indian-institute-of-technology-/Fashion-MNIST%20Classification%20using%20a%20Neural%20Network%20from%20Scratch?nw=nwusermohammed_fazal_ur_rahman
---

# Technologies Used

* Python
* NumPy
* Weights & Biases
* Keras

---

# Future Improvements

* Add L2 regularization
* Implement dropout
* Add learning rate scheduling
* Extend architecture to Convolutional Neural Networks (CNNs)

---

# Author

Mohammed Fazal Ur Rahman
