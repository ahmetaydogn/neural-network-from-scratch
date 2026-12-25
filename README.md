# Neural Network from Scratch

A small neural network library written with NumPy only. I implemented backpropagation from scratch to understand what happens inside a framework like PyTorch or TensorFlow, instead of only calling `.fit()`.

The code is in one file, [`backprop_epoch_v2.py`](backprop_epoch_v2.py). The comments track the shape of every matrix through the forward and backward passes.

## Results on MNIST

| Network | Epochs | Batch size | Learning rate | Test accuracy |
|---|---|---|---|---|
| 784 → 25 → 25 → 10 (the example in the file) | 15 | 32 | 0.1 | 96.2–96.9% over 3 seeds |
| 784 → 50 → 25 → 10 | 100 | 64 | 0.1 | 97.48% (seed 42) |

Both networks use ReLU in the hidden layers and softmax at the output, trained with plain mini-batch gradient descent. The 100-epoch network reaches 100% training accuracy, so it does overfit: there is no regularization yet.

The gradients were also compared with numerical gradients (central differences) on the softmax network. The relative error was below 1e-9.

## What is inside

- **`Dense`**: a fully connected layer with ReLU, sigmoid, softmax or linear activation
- **`Sequential`**: stacks the layers and runs the training loop
- **Initialization**: He for ReLU, Xavier for the other activations
- **Losses**: sparse categorical cross-entropy, binary cross-entropy, mean squared error
- **Numerical stability**: softmax subtracts the row maximum, and the logs are clipped

## How one training step works

1. **Forward:** each layer computes `z = a_prev @ W + b`, then `a = g(z)`.
2. **Output error:** for softmax with cross-entropy, the gradient simplifies to `dz = y_pred - y`.
3. **Backward:** going from the last layer to the first, each layer computes:
   - `dz = da * g'(z)` (hidden layers only)
   - `dW = a_prev.T @ dz / m`
   - `db = mean(dz)`
   - `da_prev = dz @ W.T`, which is passed to the previous layer
4. **Update:** `W -= lr * dW` and `b -= lr * db`.

## Running it

You need Python 3.10+ and NumPy:

```bash
pip install numpy
```

The MNIST data is not included. The example expects `mnist.pkl.gz` in the folder you run it from. One way to create it, if you have TensorFlow installed:

```python
import gzip, pickle
from tensorflow.keras.datasets import mnist

with gzip.open("mnist.pkl.gz", "wb") as f:
    pickle.dump(mnist.load_data(), f)
```

Then run:

```bash
python backprop_epoch_v2.py
```

## Using it in your own code

```python
from backprop_epoch_v2 import (
    Activation_Type, Dense, Loss_Type, Optimizer_Types, Sequential
)

model = Sequential(
    Dense(784, 50, Activation_Type.ReLU),
    Dense(50, 25, Activation_Type.ReLU),
    Dense(25, 10, Activation_Type.Softmax),
)

model.compile(Optimizer_Types.GD, Loss_Type.SparseCategoricalCrossEntropy, lr=0.1)
model.fit(x_train, y_train, epochs=20, batch_size=64)
```

`x_train` has shape `(m, 784)` with values scaled to 0–1, and `y_train` holds the class indices with shape `(m,)`.

## Not done yet

- Momentum and Adam are listed in `Optimizer_Types`, but only gradient descent is implemented.
- The loss printed for binary cross-entropy is wrong when `y` has shape `(m,)`, because `y` is not reshaped to `(m, 1)`. The gradient does reshape it, so training is not affected.
- There is no `predict` method or regularization.

## Credits

The mini-batch shuffling helper (`get_shuffled_batches`) comes from Stack Overflow.
