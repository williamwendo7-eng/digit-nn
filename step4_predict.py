"""
STEP 4 - USE YOUR TRAINED MODEL
===============================
Loads the saved weights and shows the model guessing digits it has
never seen, drawn as text art so it works anywhere (no extra libraries).

Run:
    python step4_predict.py          (after training on digits)
    python step4_predict.py mnist    (after training on mnist)
"""
import sys
import numpy as np

from step1_data import load_data
from step2_network import NeuralNetwork


def draw(pixels):
    """Print a picture using characters: darker pixel = denser character."""
    side = int(np.sqrt(len(pixels)))
    shades = " .:-=+*#%@"
    img = pixels.reshape(side, side)
    for row in img:
        print("".join(shades[int(v * 9)] * 2 for v in row))


def main(dataset, how_many=5):
    net = NeuralNetwork.load(f"model_{dataset}.npz")
    _, _, X_test, y_test = load_data(dataset)

    probs = net.forward(X_test[:how_many])
    for i in range(how_many):
        guess = int(np.argmax(probs[i]))
        confidence = probs[i][guess] * 100
        print("\n" + "-" * 30)
        draw(X_test[i])
        verdict = "CORRECT" if guess == y_test[i] else "WRONG"
        print(f"True: {y_test[i]}   Model says: {guess} ({confidence:.0f}% sure)  {verdict}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "digits")
