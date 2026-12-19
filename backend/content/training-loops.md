## Learning objectives
- Understand what a training loop does and why it is needed.  
- Identify the three core steps inside each iteration: forward pass, loss computation, backward pass & optimizer step.  
- Write a minimal training loop from scratch using PyTorch.  
- Recognize common pitfalls (forgetting `zero_grad`, wrong device placement, etc.).  

## Introduction
When we train a neural network we repeatedly show it data, let it make predictions, measure how wrong it is, and then adjust its weights. This repetitive process is called a **training loop** (sometimes “epoch loop”). Think of it as the “practice routine” for a model: each repetition helps the model improve a little more.

## Detailed explanation
A training loop is usually nested:

1. **Epoch loop** – goes over the whole dataset once.  
2. **Batch loop** – inside an epoch we process a small chunk of data (a *batch*) to fit into memory and to get smoother gradient estimates.  

For each batch we perform three operations:

| Step | What happens | Why it matters |
|------|--------------|----------------|
| **Forward pass** | Input → model → predictions $\hat{y}$ | Generates the model’s current guess. |
| **Loss computation** | Compare $\hat{y}$ with true labels $y$ using a loss function $L(\hat{y},y)$ | Quantifies error; the scalar loss tells us “how bad” we are. |
| **Backward pass & optimizer step** | Compute gradients $\nabla_\theta L$ w.r.t. each parameter $\theta$, then update $\theta \leftarrow \theta - \eta \nabla_\theta L$ (where $\eta$ is the learning rate) | Adjusts the model to reduce future loss. |

After all batches are processed, one epoch ends. We often repeat for many epochs until loss stops improving.

## Real‑life example
Imagine a **factory robot arm** that learns to pick up objects. Each day the robot tries to grasp a set of items (a batch). After each attempt it receives a score (loss) indicating how far the grasp was from perfect. The robot then tweaks its motor control parameters slightly (backward pass) and tries again tomorrow. Over many days (epochs) the robot becomes proficient. The training loop is exactly this daily practice‑and‑adjust routine.

## Math
The core update rule is simple gradient descent:

$$
\theta_{t+1} = \theta_t - \eta \, \frac{\partial L(\hat{y}, y)}{\partial \theta_t}
$$

- $\theta_t$ : model parameters at iteration $t$ (weights & biases).  
- $\eta$ : learning rate (step size).  
- $L(\hat{y}, y)$ : loss function (e.g., mean‑squared error $L = \frac{1}{N}\sum_{i=1}^N (\hat{y}_i - y_i)^2$).  

The loss gradient $\frac{\partial L}{\partial \theta}$ tells us the direction to move each parameter to reduce the loss.

## Code
Below is a minimal, runnable PyTorch training loop for a single‑layer linear regression model.

```python
import torch
from torch import nn, optim

# 1. Dummy data: y = 2x + 1 + noise
x = torch.randn(100, 1)               # 100 samples, 1 feature
y = 2 * x + 1 + 0.1 * torch.randn_like(x)

# 2. Model: simple linear layer
model = nn.Linear(1, 1)               # maps 1‑dim input → 1‑dim output

# 3. Loss and optimizer
criterion = nn.MSELoss()              # mean‑squared error
optimizer = optim.SGD(model.parameters(), lr=0.1)

# 4. Training loop
epochs = 20
batch_size = 10
for epoch in range(epochs):
    # shuffle indices each epoch
    perm = torch.randperm(x.size(0))
    x_shuffled = x[perm]
    y_shuffled = y[perm]

    for i in range(0, x.size(0), batch_size):
        xb = x_shuffled[i:i+batch_size]
        yb = y_shuffled[i:i+batch_size]

        # ---- forward pass ----
        preds = model(xb)                     # \hat{y}
        loss = criterion(preds, yb)           # compute L

        # ---- backward pass ----
        optimizer.zero_grad()                 # clear old grads
        loss.backward()                       # compute ∇θL
        optimizer.step()                      # θ ← θ - η∇θL

    print(f'Epoch {epoch+1:02d}, loss: {loss.item():.4f}')
```

**Line‑by‑line explanation**

1. Import PyTorch modules.  
2. Create synthetic data following a linear rule with noise.  
3. Define a one‑layer linear model (`nn.Linear`).  
4. Choose mean‑squared error as the loss and stochastic gradient descent (SGD) as the optimizer.  
5-6. Loop over a fixed number of epochs.  
7-9. Randomly permute data each epoch to avoid learning order bias.  
10-12. Slice a batch of size `batch_size`.  
13. Forward pass: model produces predictions `preds`.  
14. Compute loss between predictions and true `yb`.  
15. Zero out previous gradients (`optimizer.zero_grad()`).  
16. Backpropagate to fill gradients (`loss.backward()`).  
17. Update parameters (`optimizer.step()`).  
18. Print the loss of the last batch (just for illustration).  

## Common mistakes
| Mistake | Symptom | Fix |
|---------|---------|-----|
| Forgetting `optimizer.zero_grad()` | Loss keeps growing, gradients accumulate | Call `zero_grad()` before `loss.backward()`. |
| Using the whole dataset as one batch on GPU with insufficient memory | Out‑of‑memory error | Reduce `batch_size` or use a DataLoader. |
| Updating on CPU tensors while model is on GPU | Runtime error “tensor is not on the same device” | Move data and model to the same device (`.to(device)`). |
| Not shuffling data each epoch | Model may overfit to data order | Shuffle indices or use `torch.utils.data.DataLoader` with `shuffle=True`. |

## Key takeaways
- A training loop repeatedly performs **forward → loss → backward → optimizer step** for each batch.  
- Epochs let the model see the entire dataset multiple times.  
- Proper gradient handling (`zero_grad`) and device consistency are essential.  
- The loop is the same whether you train a tiny linear model or a massive transformer; only the scale changes.

## Practice
1. **Modify the code** above to use the Adam optimizer (`optim.Adam`) with a learning rate of `0.01`. Observe how quickly the loss drops.  
2. **Add a validation step**: after each epoch, compute loss on a held‑out set (no gradient update) and print both training and validation loss.  
3. **Implement early stopping**: stop training if validation loss does not improve for 3 consecutive epochs. Write the logic yourself (no external library).