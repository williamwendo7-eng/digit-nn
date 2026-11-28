"""
STEP 3 - TRAINING
=================
Training = repeat these four things many times:
    forward -> loss -> backward -> update

We don't use all images at once. We use small groups ("mini-batches"),
which is faster and actually learns better. One pass through all the
training images is called an EPOCH.

Run:
    python step3_train.py            (tiny 8x8 digits, takes seconds)
    python step3_train.py mnist      (real MNIST, takes a few minutes)
"""
import sys
import numpy as np

from step1_data import load_data, one_hot
from step2_network import NeuralNetwork, cross_entropy

# ---------- settings you can play with ----------
SETTINGS = {
    "digits": dict(hidden=32,  epochs=40, batch_size=32,  learning_rate=0.1),
    "mnist":  dict(hidden=128, epochs=15, batch_size=64,  learning_rate=0.1),
}


def accuracy(net, X, y):
    return np.mean(net.predict(X) == y)


def main(dataset):
    cfg = SETTINGS[dataset]
    print(f"Loading '{dataset}' data...")
    X_train, y_train, X_test, y_test = load_data(dataset)
    Y_train = one_hot(y_train)

    n_inputs = X_train.shape[1]                       # 64 for digits, 784 for mnist
    net = NeuralNetwork([n_inputs, cfg["hidden"], 10])
    rng = np.random.default_rng(0)

    for epoch in range(1, cfg["epochs"] + 1):
        # Shuffle each epoch so batches are different every time.
        order = rng.permutation(len(X_train))

        for start in range(0, len(X_train), cfg["batch_size"]):
            idx = order[start:start + cfg["batch_size"]]
            xb, yb = X_train[idx], Y_train[idx]

            net.forward(xb)                           # 1. guess
            gW, gb = net.backward(yb)                 # 2. work out the blame
            net.update(gW, gb, cfg["learning_rate"])  # 3. improve

        # Progress report after every epoch.
        loss = cross_entropy(net.forward(X_train), Y_train)
        print(f"Epoch {epoch:2d}/{cfg['epochs']}  loss={loss:.4f}  "
              f"train acc={accuracy(net, X_train, y_train):.3f}  "
              f"test acc={accuracy(net, X_test, y_test):.3f}")

    # The TEST accuracy is the honest score: images the model never trained on.
    print(f"\nFinal test accuracy: {accuracy(net, X_test, y_test) * 100:.1f}%")
    net.save(f"model_{dataset}.npz")
    print(f"Saved your trained model to model_{dataset}.npz")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "digits")
