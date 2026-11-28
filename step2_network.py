"""
STEP 2 - THE NEURAL NETWORK (the heart of the project)
======================================================
A network is layers of numbers (weights) that turn an input picture into
10 probabilities, one per digit.

   picture (64 pixels) -> [hidden layer] -> [output layer: 10 probabilities]

Learning has 3 ideas:
  1. FORWARD PASS : push a picture through the layers to get a guess.
  2. LOSS         : measure how wrong the guess was.
  3. BACKWARD PASS: work out how to nudge every weight to be less wrong.
                    (this is "backpropagation")
"""
import numpy as np


# ---------- small helper functions ----------

def relu(z):
    # Keeps positive numbers, turns negatives into 0.
    # This bend is what lets the network learn non-straight-line patterns.
    return np.maximum(0, z)


def softmax(z):
    # Turns 10 raw scores into 10 probabilities that add up to 1.
    # Subtracting the max is a trick to avoid huge numbers overflowing.
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(probs, Y):
    # The "loss": big when the network gives low probability to the right digit.
    # 1e-12 stops log(0) from blowing up.
    return -np.mean(np.sum(Y * np.log(probs + 1e-12), axis=1))


# ---------- the network ----------

class NeuralNetwork:
    def __init__(self, layer_sizes, seed=0):
        """
        layer_sizes example: [64, 32, 10]
           64 inputs (pixels) -> 32 hidden neurons -> 10 outputs (digits)
        """
        self.layer_sizes = layer_sizes
        rng = np.random.default_rng(seed)
        self.W = []   # weights: how strongly each input affects each neuron
        self.b = []   # biases : a per-neuron adjustable offset
        for n_in, n_out in zip(layer_sizes[:-1], layer_sizes[1:]):
            # Start with small random numbers (not zeros, or all neurons
            # would learn the same thing). The sqrt(2/n_in) scaling is
            # "He initialization", it works well with ReLU.
            self.W.append(rng.standard_normal((n_in, n_out)) * np.sqrt(2.0 / n_in))
            self.b.append(np.zeros((1, n_out)))

    # ----- 1. FORWARD PASS -----
    def forward(self, X):
        self.a = [X]    # remember every layer's output; backward pass needs them
        self.z = []     # remember pre-activation values too
        last = len(self.W) - 1
        for i in range(len(self.W)):
            z = self.a[-1] @ self.W[i] + self.b[i]   # the core maths: inputs x weights + bias
            self.z.append(z)
            self.a.append(softmax(z) if i == last else relu(z))
        return self.a[-1]   # the 10 probabilities

    # ----- 3. BACKWARD PASS (backpropagation) -----
    def backward(self, Y):
        """
        Returns the gradients: for every weight, "if I increase you a tiny bit,
        how much does the loss go up?" We then move weights the opposite way.
        """
        m = Y.shape[0]
        L = len(self.W)
        grads_W = [None] * L
        grads_b = [None] * L

        # Lovely fact: for softmax + cross-entropy, the error at the output
        # is simply (prediction - truth).
        dz = self.a[-1] - Y

        # Walk backwards from the output layer to the first layer.
        for i in reversed(range(L)):
            grads_W[i] = self.a[i].T @ dz / m
            grads_b[i] = dz.sum(axis=0, keepdims=True) / m
            if i > 0:
                da = dz @ self.W[i].T            # send the error back one layer
                dz = da * (self.z[i - 1] > 0)    # ReLU's slope is 1 if z>0 else 0
        return grads_W, grads_b

    # ----- gradient descent step -----
    def update(self, grads_W, grads_b, learning_rate):
        # Nudge every weight a small step downhill on the loss.
        for i in range(len(self.W)):
            self.W[i] -= learning_rate * grads_W[i]
            self.b[i] -= learning_rate * grads_b[i]

    # ----- using the trained network -----
    def predict(self, X):
        return np.argmax(self.forward(X), axis=1)   # pick the most likely digit

    def save(self, path):
        data = {"layer_sizes": np.array(self.layer_sizes)}
        for i, (w, b) in enumerate(zip(self.W, self.b)):
            data[f"W{i}"] = w
            data[f"b{i}"] = b
        np.savez(path, **data)

    @classmethod
    def load(cls, path):
        data = np.load(path)
        net = cls(list(data["layer_sizes"]))
        for i in range(len(net.W)):
            net.W[i] = data[f"W{i}"]
            net.b[i] = data[f"b{i}"]
        return net


if __name__ == "__main__":
    # Sanity check: a gradient check. We compare our backprop answer against
    # a slow-but-obviously-correct estimate. If they match, the maths is right.
    rng = np.random.default_rng(1)
    net = NeuralNetwork([5, 4, 3])
    X = rng.random((6, 5))
    Y = np.eye(3)[rng.integers(0, 3, 6)]

    net.forward(X)
    gW, _ = net.backward(Y)

    # Pick the weight with the biggest gradient (a zero gradient proves nothing).
    i, j = np.unravel_index(np.argmax(np.abs(gW[0])), gW[0].shape)

    eps = 1e-5
    net.W[0][i, j] += eps
    loss_up = cross_entropy(net.forward(X), Y)
    net.W[0][i, j] -= 2 * eps
    loss_down = cross_entropy(net.forward(X), Y)
    numeric = (loss_up - loss_down) / (2 * eps)

    print("Backprop gradient :", gW[0][i, j])
    print("Numeric  gradient :", numeric)
    print("They should be almost identical.")
