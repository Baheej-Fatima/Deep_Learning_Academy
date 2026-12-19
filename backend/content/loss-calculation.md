## Learning objectives
- Understand what a loss (cost) function is and why it is needed in neural networks.  
- Identify the most common loss functions for regression and classification.  
- Learn how to compute loss values by hand on a tiny dataset.  
- See a concrete real‑world scenario where loss guides learning.  
- Write a short Python script that calculates loss using NumPy and PyTorch.  

## Introduction
When we train a neural network we are trying to make its predictions as close as possible to the true answers (labels). The **loss function** measures the mismatch between the predicted values and the true values. Think of loss as a “grade” that tells the network how well it performed on a single batch of data. The training algorithm (gradient descent) then tries to **minimize** this grade.

## Detailed explanation
1. **Prediction** – The network receives an input vector **x** and outputs a vector **\(\hat{y}\)** (the hat denotes “predicted”).  
2. **Ground‑truth** – For the same input we have the true label **\(y\)**.  
3. **Loss** – A scalar function **\(L(\hat{y}, y)\)** that maps the pair \((\hat{y}, y)\) to a non‑negative number.  
   - If the prediction is perfect, loss = 0.  
   - Larger mismatches give larger loss values.  

Why a function? Because we need a smooth surface that we can differentiate. The gradients of the loss tell us how to change the network’s weights to reduce the error.

## Real‑life example
Imagine an online retailer that wants to predict the next day’s sales for a product.  
- **Input**: historical sales, day of week, promotion flag.  
- **Prediction**: the model outputs an estimated number of units to sell, \(\hat{y}\).  
- **Actual sales**: after the day ends we observe the true number, \(y\).  

If the model predicts 120 units but only 80 units are sold, the loss will be high, signaling the model to adjust its parameters (e.g., give less weight to the promotion flag). Over many days, minimizing the loss leads to more accurate inventory planning, reducing over‑stock or stock‑outs.

## Math
Two loss functions are most common for beginners:

1. **Mean Squared Error (MSE)** – used for regression (continuous targets).  
   $$L_{\text{MSE}}(\hat{y}, y) = \frac{1}{N}\sum_{i=1}^{N} (\hat{y}_i - y_i)^2$$  
   - \(N\) = number of examples in the batch.  
   - \(\hat{y}_i\) = predicted value for example *i*.  
   - \(y_i\) = true value for example *i*.  

2. **Binary Cross‑Entropy (BCE)** – used for binary classification (e.g., spam vs. not‑spam).  
   $$L_{\text{BCE}}(\hat{y}, y) = -\frac{1}{N}\sum_{i=1}^{N}\big[ y_i\log(\hat{y}_i) + (1-y_i)\log(1-\hat{y}_i) \big]$$  
   - \(\hat{y}_i\) must be a probability (output of a sigmoid).  
   - \(\log\) is the natural logarithm.  

Both formulas are simple averages of per‑example errors, making them easy to compute by hand.

## Code
Below is a minimal example that computes both losses with **NumPy** and verifies them with **PyTorch**.

```python
import numpy as np
import torch
import torch.nn.functional as F

# 1️⃣ Dummy data: 3 examples
y_true = np.array([2.0, 0.0, 1.0])          # true values (regression)
y_pred = np.array([2.5, -0.1, 0.8])         # model predictions

# ----- Mean Squared Error with NumPy -----
mse_numpy = np.mean((y_pred - y_true) ** 2)
print("MSE (NumPy):", mse_numpy)           # → 0.173...

# ----- Binary Cross‑Entropy with NumPy -----
# Convert to probabilities (sigmoid) for illustration
logits = np.array([0.2, -1.5, 3.0])         # raw scores
probs = 1 / (1 + np.exp(-logits))          # sigmoid
y_binary = np.array([0, 0, 1])             # true class labels

bce_numpy = -np.mean(y_binary * np.log(probs) +
                     (1 - y_binary) * np.log(1 - probs))
print("BCE (NumPy):", bce_numpy)           # → 0.361...

# ----- Same calculations with PyTorch (for automatic grad) -----
y_true_t = torch.tensor(y_true, dtype=torch.float32)
y_pred_t = torch.tensor(y_pred, dtype=torch.float32)
mse_torch = F.mse_loss(y_pred_t, y_true_t)   # default reduction='mean'
print("MSE (PyTorch):", mse_torch.item())

logits_t = torch.tensor(logits, dtype=torch.float32)
y_binary_t = torch.tensor(y_binary, dtype=torch.float32)
bce_torch = F.binary_cross_entropy_with_logits(logits_t, y_binary_t)
print("BCE (PyTorch):", bce_torch.item())
```

**Explanation line by line**

1. Import NumPy and PyTorch.  
2. Create tiny arrays for true values and predictions.  
3. Compute MSE by squaring the difference, averaging, and printing.  
4. For BCE we first turn raw scores (`logits`) into probabilities using the sigmoid formula.  
5. Apply the BCE formula manually with NumPy.  
6. Repeat both losses with PyTorch’s built‑in functions (`F.mse_loss`, `F.binary_cross_entropy_with_logits`) which also support gradient back‑propagation.

## Common mistakes
| Mistake | Why it hurts | Fix |
|--------|--------------|-----|
| Forgetting to **average** over the batch (using sum instead of mean) | Loss scale depends on batch size, causing unstable learning rates. | Use `np.mean` or `reduction='mean'` in PyTorch. |
| Feeding **raw logits** to BCE without a sigmoid | Logits can be >1 or <0, making `log(1‑\hat{y})` undefined. | Use `binary_cross_entropy_with_logits` (PyTorch) or apply sigmoid first. |
| Mixing up **prediction** and **label** order in the formula | Loss value stays the same for MSE but not for BCE; gradients become wrong. | Keep the order `(prediction, target)` as required by the library. |
| Ignoring **numerical stability** (e.g., log(0)) | Leads to `nan` loss. | Clamp probabilities to a tiny epsilon (`1e-7`) before taking log. |

## Key takeaways
- Loss quantifies how far predictions are from true values; training aims to **minimize** it.  
- MSE is the go‑to loss for regression; BCE (or its multi‑class extension) is the go‑to for classification.  
- Always average the loss over the batch and ensure predictions are in the correct range (probabilities for BCE).  
- Libraries provide ready‑made, numerically stable loss functions—use them unless you have a special need.  

## Practice
1. **Manual MSE**: Given true values `[3, -1, 2]` and predictions `[2.5, 0, 2]`, compute the MSE by hand and verify with NumPy.  
2. **Binary cross‑entropy**: For logits `[0.0, 2.0, -2.0]` and true labels `[0, 1, 0]`, compute the BCE loss manually (apply sigmoid first).  
3. **Coding**: Write a short PyTorch training loop for a single linear layer that predicts a single continuous target and prints the MSE after each epoch (use a synthetic dataset of 10 points).  

---  

*Happy learning! 🎓*