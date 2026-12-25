import sys
import pickle

import numpy as np
from enum import Enum
import gzip

class Activation_Type(Enum):
    ReLU = 0 # Rectified Linear Unit
    Sigmoid = 1
    Softmax = 2
    Linear = 3

class Loss_Type(Enum):
    MeanSquaredError = 0
    BinaryCrossEntropy = 1
    SparseCategoricalCrossEntropy = 2

class Optimizer_Types(Enum):
    GD = 0
    Momentum = 1 # i'll add it later
    ADAM = 2 # i'll add it later


# Full Dense
class Dense:
    def __init__(self, n_in: int, n_out: int, activation = Activation_Type.ReLU):
        self.activation = activation

        # W's shape: (n_in, n_out), b's shape: (n_out, )
        self.W = np.random.randn(n_in, n_out) * self.normalization(n_in) # He Normalization - FanIn
        self.b = np.zeros(n_out)

    def normalization(self, n_in):
        normalization_factor: float
        match self.activation:
            case Activation_Type.ReLU:
                normalization_factor = np.sqrt(2 / n_in) # he_normalization - FanIn

            case Activation_Type.Sigmoid | Activation_Type.Softmax | Activation_Type.Linear:
                normalization_factor = np.sqrt(1 / n_in) # xavier_normalization - FanIn

            case _:
                raise ValueError(f"For this activation '{self.activation}' no normalization defined.")
        return normalization_factor

    def logit(self, x: np.ndarray) -> np.ndarray:
        return x @ self.W + self.b

    def g(self, z: np.ndarray) -> np.ndarray:
        match self.activation:
            case Activation_Type.ReLU:
                return np.maximum(0, z)

            case Activation_Type.Sigmoid:
                return 1 / (1 + np.exp(-z))

            case Activation_Type.Softmax:
                row_max = np.max(z, axis=1, keepdims=True)
                z = z - row_max

                exp_act = np.exp(z)
                row_sum = np.sum(exp_act, axis=1, keepdims=True)
                exp_act = exp_act / row_sum
                return exp_act

            case Activation_Type.Linear:
                return z

    def g_prime(self, z: np.ndarray) -> np.ndarray:
        match self.activation:
            case Activation_Type.ReLU:
                return (z > 0).astype(float)

            case Activation_Type.Sigmoid:
                activation_prime = self.g(z)
                return activation_prime * (1 - activation_prime) # Since sigmoid's derivative is equal to g(z) * (1 - g(z))

            case Activation_Type.Linear:
                return np.ones_like(z)

            case Activation_Type.Softmax:
                raise NotImplementedError

    def forward(self, a_prev: np.ndarray) -> np.ndarray:
        # Assume a_prev's shape is          (m, n_in)
        # Since W's shape is                (n_in, n_out)
        # Product of them will be (m, n_in) * (n_in, n_out) = (m, n_out)
        # Since b is a 1D array and it's shape is (n_out, ) numpy will automatically turn it into an 2D array to add those'em up
        self.a_prev = a_prev # It's shape is equal to:                     (m, n_in)
        self.z = self.logit(self.a_prev) # So z's shape will be:           (m, n_out)
        activations = self.g(self.z) # Activations' shape also equal to:   (m, n_out)
        return activations

    # error's shape: (m, n_out) 2D array
    def backward(self, error: np.ndarray, is_dz = False) -> np.ndarray:
        m = self.z.shape[0]

        # z's shape: (m, n_out) then dz's shape also: (m, n_out) aswell
        # and error's shape is equal to (m, n_out)
        # The multipcly of these two will mask the dz
        if not is_dz:
            dz = self.g_prime(self.z) * error # dz's shape: (m, n_out)
        else:
            dz = error # Output layer: loss_gradient already gives dZ = A − Y, so no g_prime

        # It's shape has to be equal to a_prev, so: (m, n_in)
        # dz's shape: (m, n_out)
        # W's shape:  (n_in, n_out), so transpose of it'll be: (n_out, n_in)
        # So Product of these two will be: (m, n_out) @ (n_out, n_in) = (m, n_in)
        # Which is exacly equal to a_prev's shape
        self.da = dz @ self.W.T
        
        # self.a_prev.T's shape is equal to (n_in, m) since a_prev's shape (m, n_in)
        # dz's shape is equal to (m, n_out)
        # So, product of these two will be: (n_in, m) @ (m, n_out) = (n_in, n_out)
        self.dW = (self.a_prev.T @ dz) / m # self.dW's Shape: (n_in, n_out)

        # It'll sum up the columns so if you have (m, n_out) shape
        # That means you have n_out columns, and np.sum(axis=0) will give you sum of the rows that a columns has
        # That means it'll return a (n_out, ) shape vector. that is exactly what we want
        self.db = np.mean(dz, axis=0)
    
        return self.da

    # i should update that method when i add any optimizer
    def update(self, lr: float):
        self.W = self.W - lr * self.dW
        self.b = self.b - lr * self.db


class Sequential:
    def __init__(self, *denses: Dense):
        self.denses = denses

    # For first step; we'll assume the output layer just for sigmoid and softmax
    def compile(self, optimizer: Optimizer_Types, loss: Loss_Type, lr: float):
        self.optimizer = optimizer
        self.loss = loss
        self.lr = lr

    # It takes Input's not as a Dense Layer, Layers didn't include the input
    # Probably Mini-Batch GD will work but should impelement an optimizer (ADAM) or different type of an optimizer for performance
    def fit(self, x: np.ndarray, y: np.ndarray, epochs: int, batch_size=32):
        y = self.fix_y(y)
        activations: np.ndarray

        for epoch in range(epochs):
            epoch_losses = []
            # now it's time to make forward prop
            # and then calculating gradients | so we call our backward in that layer
            # then optimizers prop                
            # so; forward -> gradients -> backward -> optimizer

            for batch_x, batch_y in self.get_shuffled_batches(x, y, batch_size=batch_size):
                activations = batch_x
                for layer in self.denses: # forward prop
                    activations = layer.forward(activations) # so we did forward with that step

                # Printing loss - activations mean predictions in here
                epoch_losses.append(self.loss_value(activations, batch_y))

                # y_pred - y | calculate once, hidden layer's do not calculate it
                output_err = self.loss_gradient(activations, batch_y)
                da = self.denses[-1].backward(output_err, True) # last layer with is_dz flag True

                # self.denses -> [L1, L2, L3]
                # list(reversed(self.denses)) -> [L3, L2, L1]
                # So (list(reversed(self.denses)))[1: ] -> [L2, L1]
                for layer in list(reversed(self.denses))[1: ]: # back prop
                    da = layer.backward(da)
                    
                for layer in self.denses: # calculating gradients
                    layer.update(self.lr)
                
            print(f"Epoch {epoch} | loss: {np.mean(epoch_losses):.4f}")
            
        return epoch_losses


    # It calculates; how much we fucked up
    # It's just for monitoring, training doesn't need this at all (the thermometer, not the compass)
    # Returns a single number: the average loss over the batch
    def loss_value(self, predictions: np.ndarray, y: np.ndarray) -> float:
        m = predictions.shape[0] # Batch size, predictions' shape: (m, n_out)
        match self.loss:
            case Loss_Type.MeanSquaredError:
                err = np.mean((predictions - y.reshape(-1 ,1)) ** 2)

            case Loss_Type.BinaryCrossEntropy:
                # log(0) = -inf, so we keep predictions in [eps, 1 - eps]
                # upper bound is 1 - eps, NOT eps - 1 (that was the nan bug)
                eps = 1e-15
                predictions = np.clip(predictions, eps, 1 - eps)

                # If y = 1 only the first term works, if y = 0 only the second one works
                # y's shape has to be (m, 1) like predictions, otherwise numpy broadcasts it to (m, m) silently
                err = -((y * np.log(predictions)) + (1 - y) * np.log(1 - predictions))
                err = np.mean(err) # Per-sample losses -> one number

            case Loss_Type.SparseCategoricalCrossEntropy:
                # y is NOT one-hot here, it's class indices with shape (m, )
                # So we make pairs of (row, column): row i -> column y[i]
                # np.arange(m) gives the rows: [0, 1, ... , m-1], y gives the correct classes' columns
                selected_rows = np.arange(m), y

                eps = 1e-15
                predictions = np.clip(predictions, eps, 1 - eps)

                # Fancy indexing: picks only the correct class' probability from every row's shape: (m, ) 1D
                # Other classes don't matter for the loss value since their y is 0
                predictions = -np.log(predictions[selected_rows])
                err = np.mean(predictions) # Average over the batch -> one number
        return err

    
    # It decides which parameters gonna change which way
    
    # For SparseCategorialCrossEntropy
    # So i should create a zero array with the same shape of predictions?
    # And thenmake Fancy Indexing with [np.arange(m), y] ?
    # Then equal those zero_array[np.arange(m), y] -= 1 ?
    # no, that thought was wrong, i should copy the original predictions and make the changes on it
    # because if you substract 1 from the true one, all the classes will go opposite directions to the true class goes
    # and that will make gradient move to true direction; true direction means the way the gradient down
    # so the way that makes loss smaller

    # So; basically calculates the: dz = y_pred - y
    # Just like the compute_grad() in my own logistic_regression.py file
    def loss_gradient(self, predictions: np.ndarray, y: np.ndarray) -> np.ndarray:
        m = predictions.shape[0]

        match self.loss:
            case Loss_Type.SparseCategoricalCrossEntropy:
                grad = predictions.copy() # to protect original predictions
                correct_class_idx = (np.arange(m), y) # to clarify FancyIndexing (rows, correct class columns)
                grad[correct_class_idx] -= 1 # only substract 1 from correct classes

            case Loss_Type.BinaryCrossEntropy:
                # if we didn't y.reshape(-1, 1). Assume:
                # predictions = [[0.9],   y = [1, 0, 1]    If you apply y.reshape(-1, 1) then y will be: [[1],
                #                [0.2],                                                                   [0],
                #                [0.6]].                                                                  [1]]
                # So it wont cause any brodcasting errors
                grad = predictions - y.reshape(-1, 1) # we make y's shape (m, 1) to avoid (m, m) return to broadcast

            case Loss_Type.MeanSquaredError:
                grad = predictions - y.reshape(-1, 1)
                
            case _:
                raise ValueError(f"{self.loss} for this loss gradient is not defined")

        return grad  # we dont divide it to m, dividing is backward's job
            
    # i took it from stackoverflow
    def get_shuffled_batches(self, x: np.ndarray, y: np.ndarray, batch_size: int):
        indices = np.random.permutation(len(x))
        for i in range(0, len(x), batch_size):
            batch_idx = indices[i : i + batch_size]
            yield x[batch_idx], y[batch_idx]

    def fix_y(self, y: np.ndarray):
        match self.loss:
            case Loss_Type.SparseCategoricalCrossEntropy | Loss_Type.BinaryCrossEntropy:
                y = np.round(y).astype(int)
            case _:
                y = y
        return y







# Main Py

if __name__ == "__main__":
    f = gzip.open('mnist.pkl.gz', 'rb')
    if sys.version_info < (3,):
        data = pickle.load(f)
    else:
        data = pickle.load(f, encoding='bytes')
    f.close()
    (x_train, y_train), (x_test, y_test) = data

    print(f"x_train's shape: {x_train.shape}\ny_train's shape: {y_train.shape}")

    model = Sequential(
        Dense(784, 25, Activation_Type.ReLU),
        Dense(25, 25, Activation_Type.ReLU),
        Dense(25, 10, Activation_Type.Softmax)
        )

    model.compile(Optimizer_Types.GD, Loss_Type.SparseCategoricalCrossEntropy, 0.1)

    # Normalization and reshaping
    x_train = x_train.astype(float) / 255
    x_train = x_train.reshape(len(x_train), -1)

    x_test = x_test.astype(float) / 255
    x_test = x_test.reshape(len(x_test), -1)

    print(x_train.shape)

    losses = model.fit(x_train, y_train, epochs=15, batch_size=32)