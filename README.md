# Simple Neural Network from Scratch

**A minimalist implementation of a neural network in Python using NumPy — no external ML frameworks required.**

---

## **Overview**

This project demonstrates how to build a **fully functional neural network from scratch**. It includes:

* **Forward Propagation** – computing outputs through layers.
* **Backward Propagation** – updating weights with gradient descent.
* **Activation Functions** – Sigmoid and its derivative.
* **Training Example** – Solving the classic XOR problem.

This is perfect for beginners who want to **learn the inner workings of neural networks** without using TensorFlow or PyTorch.

---

## **Folder Structure**

```
neural_network_project/
│
├── models/                # Neural network class
├── utils/                 # Activation and loss functions
├── experiments/           # Training scripts
├── requirements.txt
└── README.md
```

---

## **Features**

* Fully vectorized computations with NumPy
* Modular design for easy expansion (add more layers, activation functions, loss functions)
* Easy to understand and customize
* Can be used as a learning tool for backpropagation, gradient descent, and neural network fundamentals

---

Sure! Here’s an improved **Getting Started** section with more complete commands for creating and using a virtual environment across different operating systems:

---

## **Getting Started**

1. **Clone the repository:**

```bash
git clone https://github.com/DeveloperAromal/XOR_NeuralNetwork.git
cd XOR_NeuralNetwork
```

2. **Create a virtual environment (optional but recommended):**

```bash
python -m venv venv
```

3. **Activate the virtual environment:**

* **Windows (PowerShell):**

```bash
.\venv\Scripts\Activate.ps1
```

* **Windows (Command Prompt):**

```bash
.\venv\Scripts\activate
```

* **macOS / Linux:**

```bash
source venv/bin/activate
```

4. **Install dependencies:**

```bash
pip install -r requirements.txt
```

5. **Run the XOR training script:**

```bash
python main.py
```
---

## **Learning Outcomes**

By using this project, you will learn:

* How neural networks process inputs and produce outputs
* How backpropagation adjusts weights to minimize error
* Why hidden layers are necessary for non-linear problems like XOR
* The importance of activation functions and learning rates

---

## **Future Improvements**

* Add support for **multiple hidden layers**
* Implement additional **activation functions** (ReLU, Tanh, Softmax)
* Add **different loss functions** (MSE, Cross-Entropy)
* Visualize training progress with plots

