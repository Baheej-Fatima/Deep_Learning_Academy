## Learning objectives
- Understand why model optimization matters and what it aims to achieve.  
- Identify the main techniques: learning‑rate scheduling, weight decay, gradient clipping, and early stopping.  
- Learn how to apply these techniques in a simple PyTorch model.  
- Recognize common pitfalls and how to avoid them.  

## Introduction
When you finish training a neural network, the raw output is often good but not *optimal*. Small adjustments to the training process can dramatically improve accuracy, reduce over‑fitting, and make the model faster to run. This set of adjustments is called **model optimization**. Think of it as fine‑tuning a musical instrument: the notes are already there, but you tighten the strings so the melody sounds better.

## Detailed explanation
1. **Learning‑rate scheduling** – the learning rate ($\eta$) controls how big each weight update is. A schedule reduces $\eta$ as training progresses, allowing large steps early (to escape bad valleys) and small steps later (to settle into a good minimum).  
2. **Weight decay (L2 regularization)** – adds a penalty $ \lambda \|w\|_2^2 $ to the loss, encouraging smaller weights and reducing over‑fitting. $\lambda$ is the decay factor.  
3. **Gradient clipping** – caps the norm of the gradient $\|\nabla L\|$ to a maximum value $C$, preventing exploding gradients especially in recurrent networks.  
4. **Early stopping** – monitors validation loss; training stops when the loss stops improving for $p$ consecutive epochs, saving the best model.

All these tricks are **orthogonal**: you can combine them, and each tackles a different source of error.

## Real-life example
Imagine you are training a computer vision model to detect defects on a production line. The camera captures thousands of images per hour, and the model must make predictions in real time.  
- **Learning‑rate scheduling** ensures the model quickly learns the obvious defect patterns, then fine‑tunes to subtle variations.  
- **Weight decay** prevents the model from memorizing the exact lighting conditions of the factory, making it robust to day‑to‑day changes.  
- **Gradient clipping** avoids sudden spikes that could crash the inference server.  
- **Early stopping** saves you from wasting compute time once the model’s performance plateaus, letting you deploy faster.

## Math
The total loss with weight decay is  

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{data}} + \lambda \sum_{i} w_i^2,
$$  

where  
- $\mathcal{L}_{\text{data}}$ is the usual cross‑entropy or MSE,  
- $w_i$ are the model parameters,  
- $\lambda$ is the weight‑decay coefficient.

During an update with gradient clipping, the gradient $g = \nabla \mathcal{L}_{\text{total}}$ is modified as  

$$
g_{\text{clipped}} = 
\begin{cases}
g & \text{if } \|g\|_2 \le C,\\[4pt]
C \frac{g}{\|g\|_2} & \text{otherwise},
\end{cases}
$$  

where $C$ is the clipping threshold.

## Code
Below is a minimal PyTorch example that trains a tiny MLP on the Iris dataset, using all four optimization tricks.

```python
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1️⃣ Load and preprocess data
X, y = load_iris(return_X_y=True)
X = StandardScaler().fit_transform(X)          # zero‑mean, unit‑var
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42)

X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
X_val   = torch.tensor(X_val,   dtype=torch.float32)
y_val   = torch.tensor(y_val,   dtype=torch.long)

# 2️⃣ Simple model
model = nn.Sequential(
    nn.Linear(4, 16),
    nn.ReLU(),
    nn.Linear(16, 3)
)

# 3️⃣ Optimizer with weight decay
optimizer = optim.SGD(model.parameters(), lr=0.1, weight_decay=1e-4)

# 4️⃣ Learning‑rate scheduler (step decay)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)

criterion = nn.CrossEntropyLoss()

best_val_loss = float('inf')
patience = 5          # early‑stopping patience
no_improve = 0

for epoch in range(100):
    model.train()
    optimizer.zero_grad()
    logits = model(X_train)
    loss = criterion(logits, y_train)

    # 5️⃣ Gradient clipping
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

    optimizer.step()
    scheduler.step()          # adjust learning rate

    # ---- validation ----
    model.eval()
    with torch.no_grad():
        val_logits = model(X_val)
        val_loss = criterion(val_logits, y_val).item()

    print(f'Epoch {epoch:03d} | Train loss {loss.item():.4f} | Val loss {val_loss:.4f}')

    # 6️⃣ Early stopping check
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_state = model.state_dict()
        no_improve = 0
    else:
        no_improve += 1
        if no_improve >= patience:
            print('Early stopping triggered')
            model.load_state_dict(best_state)
            break
```

**Line‑by‑line notes**

1. Import libraries.  
2. Standard‑scale features – helps learning rate behave consistently.  
3. Split into training/validation sets.  
4. Convert NumPy arrays to PyTorch tensors.  
5. Define a two‑layer MLP.  
6. Use SGD with a small `weight_decay` (L2 regularization).  
7. `StepLR` halves the learning rate every 30 epochs.  
8. Compute loss, back‑propagate, then clip gradients to norm ≤ 1.0.  
9. Update parameters and scheduler.  
10. Evaluate on validation set, print losses.  
11. If validation loss improves, save the model; otherwise count epochs without improvement. Stop after `patience` epochs.

## Common mistakes
| Mistake | Why it hurts | Fix |
|---------|--------------|-----|
| Using a *fixed* large learning rate | Overshoots minima, never converges | Add a scheduler or manually decay $\eta$. |
| Setting weight decay too high | Weights shrink to near zero → under‑fit | Start with $\lambda = 1e-4$ and tune. |
| Forgetting to clip gradients in RNNs | Exploding gradients cause NaNs | Apply `clip_grad_norm_` or `clip_grad_value_`. |
| Early stopping on training loss | Stops before over‑fitting is detected | Monitor validation loss (or accuracy). |

## Key takeaways
- Model optimization is about *how* you train, not just *what* you train.  
- Learning‑rate schedules, weight decay, gradient clipping, and early stopping each address a specific training issue.  
- Combining them is safe and often yields the best performance.  
- Always validate the effect of each trick; more is not always better.

## Practice
1. **Learning‑rate experiment**: Train the same MLP with a constant learning rate of `0.1` and with a cosine annealing scheduler. Plot training loss curves and note the difference.  
2. **Weight decay tuning**: Try $\lambda = 0$, $1e-4$, $1e-2$ on the Iris task. Which value gives the highest validation accuracy?  
3. **Early stopping test**: Remove the early‑stopping block and let training run for 200 epochs. Compare the final validation loss to the model saved by early stopping. Explain the result.