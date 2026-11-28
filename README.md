# Digit Recognizer: a neural network from scratch (NumPy only)

Cost: **free**. Libraries: NumPy and scikit-learn (only used to download data).

## Files, in the order to read and run them

| File | What it does |
|------|--------------|
| `step1_data.py` | Loads digit images, scales pixels, splits train/test, one-hot labels |
| `step2_network.py` | The neural network: forward pass, loss, backpropagation, update |
| `step3_train.py` | The training loop (mini-batches, epochs, progress printout) |
| `step4_predict.py` | Loads your saved model and shows its guesses as text art |

## Run it locally (VS Code or terminal)

```
pip install numpy scikit-learn
python step1_data.py
python step2_network.py
python step3_train.py
python step4_predict.py
```

## Run it on Google Colab (no install)

1. Go to colab.research.google.com and make a new notebook.
2. Click the folder icon on the left, then upload all four `.py` files.
3. In a cell, run each command with `!` in front:

```
!python step2_network.py
!python step3_train.py
!python step4_predict.py
```

Colab already has NumPy and scikit-learn.

## What you should see

- `step2_network.py`: two nearly identical gradient numbers (proves backprop is right).
- `step3_train.py`: loss going down, accuracy going up, around 97% test accuracy.
- `step4_predict.py`: digits drawn in text with the model's guess under each.

## Experiments (this is where the learning happens)

Open `step3_train.py` and change `SETTINGS`, then re-run:

1. Set `learning_rate` to `0.001`, then `1.0`. What happens to the loss?
2. Change `hidden` from 32 to 4, then to 128. Does accuracy change?
3. Set `epochs` to 3. Is it still good?
4. Run `python step3_train.py mnist` for the real 28x28 dataset.

## Prompts to paste into a free AI to learn more

- "Explain `backward()` in step2_network.py line by line like I'm a beginner."
- "Add a second hidden layer to my network. I pass layer_sizes to NeuralNetwork."
- "Add momentum to the update step and explain why it helps."
- "Add matplotlib to plot the loss curve from step3_train.py."
- "Let me draw a digit in the browser and have my model guess it."

## Next steps

1. Rebuild the same model in PyTorch (about 20 lines) and compare.
2. Try a new dataset (Fashion-MNIST) with the same code.
3. Build a small web app around the saved model.
