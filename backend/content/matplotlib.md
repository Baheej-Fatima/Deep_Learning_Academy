## Learning objectives
- Make line plots and scatter plots
- Plot a training loss curve

## Introduction
A graph shows whether your model is learning. The loss curve is the first debugging tool of every deep learning engineer.

## Analogy
A graph is your model's ECG: its shape tells you how healthy training is.

## Real-life example
A doctor watches a heart-rate graph, not a list of 10,000 numbers. In the same way you watch the loss curve to see whether your model is learning or just memorizing.

## Code
```python
import matplotlib.pyplot as plt
train = [0.9, 0.6, 0.4, 0.3, 0.25]
val   = [1.0, 0.7, 0.5, 0.5, 0.55]
plt.plot(train, label="train")
plt.plot(val, label="validation")
plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend(); plt.show()
```
Line by line: each `plot` draws one line. `label` and `legend` name the lines. `show()` displays the figure.

## Common mistakes
- Forgetting axis labels.
- Looking only at training loss. Always check validation loss too: if training loss keeps falling while validation loss rises, the model is overfitting.

## Key takeaways
Plot the loss curve after every experiment.

## Practice
1. In the data above, from which epoch does overfitting seem to start?
2. Use `plt.scatter` to plot two random lists.
