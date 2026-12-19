## Learning objectives
- Understand what **learning rate**, **epochs**, and **batches** are in neural network training.  
- Know how each hyper‑parameter influences model performance and training time.  
- Be able to choose reasonable values for a simple problem.  

## Introduction
When we train a neural network we repeatedly show it data, let it make predictions, compare those predictions to the true answers, and then *adjust* the network’s weights. This loop is controlled by three knobs:

1. **Learning rate** – how big a step we take in the direction that reduces error.  
2. **Epochs** – how many times we go through the entire training set.  
3. **Batches** – how many samples we use to compute one weight update.

Think of it like learning to ride a bike: the learning rate is how far you lean each time you correct your balance, epochs are the number of practice rides, and batches are whether you practice on a short stretch of road (small batch) or the whole city block (large batch).

## Detailed explanation
### Learning rate ($\eta$)
- After each weight update we compute  
  $$ w \leftarrow w - \eta \, \nabla L(w) $$  
  where $L(w)$ is the loss and $\nabla L(w)$ its gradient.  
- A **large $\eta$** makes big jumps – training can be fast but may overshoot the optimum.  
- A **small $\eta$** makes tiny steps – training is stable but can be painfully slow or get stuck in a flat region.

### Epochs
- One **epoch** = one full pass over all training examples.  
- If the dataset has $N$ samples and we train for $E$ epochs, the model sees $N \times E$ samples in total (though possibly in different order each epoch).

### Batches (mini‑batch size $B$)
- Instead of using all $N$ samples to compute $\nabla L$, we split them into batches of size $B$.  
- For each batch we compute a gradient estimate and update the weights.  
- Number of weight updates per epoch = $\lceil N / B \rceil$.

The three interact:
- **Large batch** → fewer updates per epoch → each update is more accurate but slower to react.  
- **Small batch** → noisy gradient → can help escape shallow minima but may need more epochs.  

## Real‑life example
Imagine a **factory that assembles smartphones**.  
- **Learning rate** is like the speed of the conveyor belt: too fast and parts may be misaligned (overshoot), too slow and production drags.  
- **Epochs** are the number of complete production cycles the factory runs before evaluating quality.  
- **Batches** are the size of a work‑team handling a subset of phones at a time. A small team (small batch) can quickly adjust to a defect (noisy feedback), while a large team (large batch) gives a more reliable assessment but reacts slower to problems.

## Math
The core update rule for a single weight $w$ in stochastic gradient descent (SGD) is:

$$
w_{t+1} = w_t - \eta \frac{1}{B}\sum_{i=1}^{B} \frac{\partial \ell\big(y_i, \hat{y}_i(w_t)\big)}{\partial w}
$$

- $t$ – iteration number (one batch update).  
- $\eta$ – learning rate.  
- $B$ – batch size.  
- $\ell(\cdot)$ – loss for one sample (e.g., mean‑squared error).  
- $y_i$ – true label, $\hat{y}_i$ – model prediction.

## Code
Below is a minimal PyTorch example that trains a single‑layer linear model on a tiny synthetic regression problem.

```python
import torch               # import PyTorch
import torch.nn as nn      # neural‑network building blocks
import torch.optim as optim

# 1️⃣ Create dummy data: y = 2x + 1 + noise
x = torch.unsqueeze(torch.linspace(-1, 1, 100), dim=1)   # shape (100,1)
y = 2 * x + 1 + 0.2 * torch.randn_like(x)               # noisy targets

# 2️⃣ Define a simple linear model
model = nn.Linear(1, 1)          # one input, one output

# 3️⃣ Choose loss and optimizer (learning rate = 0.1)
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.1)

batch_size = 20                  # B = 20
epochs = 30                      # E = 30

# 4️⃣ Training loop
for epoch in range(epochs):
    # shuffle indices each epoch for better generalisation
    perm = torch.randperm(x.size(0))
    x_shuffled = x[perm]
    y_shuffled = y[perm]

    for i in range(0, x.size(0), batch_size):
        xb = x_shuffled[i:i+batch_size]
        yb = y_shuffled[i:i+batch_size]

        optimizer.zero_grad()               # clear previous gradients
        preds = model(xb)                    # forward pass
        loss = criterion(preds, yb)          # compute loss
        loss.backward()                      # back‑propagation
        optimizer.step()                     # weight update (uses η = 0.1)

    print(f'Epoch {epoch+1:02d}, loss: {loss.item():.4f}')
```

**Line‑by‑line explanation**

1. Import PyTorch modules.  
2. Generate 100 points `x` uniformly from –1 to 1 and corresponding noisy targets `y`.  
3. `nn.Linear(1,1)` creates a model with weight $w$ and bias $b$.  
4. `MSELoss` is the mean‑squared error loss; `optim.SGD` implements stochastic gradient descent with learning rate `lr=0.1`.  
5. Set batch size (`B=20`) and epochs (`E=30`).  
6‑15. For each epoch we shuffle data, then iterate over batches, compute predictions, loss, gradients, and finally update weights using the learning rate.  

## Common mistakes
| Mistake | Why it hurts | Fix |
|---------|--------------|-----|
| Learning rate too high | Loss diverges, weights become NaN | Start with $10^{-3}$–$10^{-1}$, watch loss curve |
| Too few epochs | Model stops before reaching good performance | Plot loss; stop when it plateaus |
| Batch size = 1 (pure SGD) on tiny data | Very noisy updates, may need many epochs | Use mini‑batches (e.g., 16‑64) |
| Forgetting to shuffle each epoch | Model sees same order → slower convergence | `torch.randperm` or `shuffle=True` in data loaders |

## Key takeaways
- **Learning rate** controls step size; pick it carefully and consider schedules (e.g., decay).  
- **Epochs** determine how many full passes the model makes; monitor validation loss to avoid over‑training.  
- **Batch size** balances gradient accuracy vs. computational efficiency; common values are powers of two (32, 64, 128).  
- All three are hyper‑parameters; tuning them together yields the best training dynamics.

## Practice
1. **Experiment**: Using the code above, try learning rates `0.01`, `0.1`, and `1.0`. Plot the loss curves and describe what you observe.  
2. **Batch effect**: Keep learning rate `0.1` and epochs `30`, but change batch size to `5`, `20`, and `100`. How does training speed and final loss change?  
3. **Early stopping**: Modify the loop to stop training when the loss improvement between epochs is less than `1e-4`. Implement this and report after how many epochs training stopped for batch size `20`.