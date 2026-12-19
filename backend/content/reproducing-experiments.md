## Learning objectives
- Understand why reproducing experiments is essential in deep learning research.  
- Identify the key components that must be recorded to enable exact replication.  
- Learn practical steps to make your own experiments reproducible.  
- Recognize common pitfalls that break reproducibility and how to avoid them.  

## Introduction
When you read a paper that claims a new model achieves 95 % accuracy, you want to verify that claim yourself. In research and industry this is called **reproducing** (or replicating) an experiment. If you cannot obtain the same results, the claim is questionable and future work built on it may be flawed. Reproducibility also lets others build on your work without reinventing the wheel.

## Detailed explanation
Reproducibility hinges on **controlling** everything that influences the outcome:

1. **Data** – exact files, splits (train/validation/test), preprocessing steps, and random shuffling.  
2. **Code** – the exact version of every script, library, and framework used.  
3. **Environment** – Python version, OS, GPU/CPU drivers, and library dependencies.  
4. **Randomness** – seeds for NumPy, PyTorch/TensorFlow, and any other RNG.  
5. **Hardware** – number of GPUs, batch size, and any nondeterministic ops (e.g., cuDNN).

By documenting each of these items, anyone (including your future self) can rerun the experiment and obtain the same numbers, up to a tiny numerical tolerance.

## Real‑life example
Imagine a company that builds a recommendation system for an online store. The data science team reports that a new neural‑collaborative‑filter model improves click‑through rate by 3 %. The marketing department wants to roll out the model to all users, but first the engineering team must **reproduce** the experiment on a staging server to ensure the gain holds under production conditions. They copy the exact dataset snapshot, lock the Docker image to the same library versions, set the same random seed, and run the training script. Only after they see the same 3 % lift do they trust the result and deploy it. This concrete workflow shows why reproducibility is not a luxury—it’s a safety net for business decisions.

## Math
No heavy math is required for this topic, but we can formalize the idea of a deterministic experiment:

$$
\text{Result} = f(\text{Data}, \text{Code}, \text{Env}, \text{Seed})
$$

- $f$ – the training pipeline (a deterministic function once all inputs are fixed).  
- $\text{Data}$ – raw files + preprocessing.  
- $\text{Code}$ – source files and library versions.  
- $\text{Env}$ – OS, hardware, and driver details.  
- $\text{Seed}$ – all random number generator seeds.

If any argument changes, the output may change.

## Code
Below is a minimal reproducible PyTorch example that trains a single‑layer linear model on synthetic data.

```python
import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# 1️⃣ Set seeds for reproducibility
seed = 42
random.seed(seed)               # Python's built‑in RNG
np.random.seed(seed)            # NumPy RNG
torch.manual_seed(seed)         # PyTorch CPU RNG
torch.cuda.manual_seed_all(seed)  # PyTorch GPU RNG

# 2️⃣ Force deterministic algorithms (may slow down training)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# 3️⃣ Create synthetic data
X = np.random.randn(100, 10).astype(np.float32)   # 100 samples, 10 features
y = (X.sum(axis=1) > 0).astype(np.float32)       # Binary label

X_tensor = torch.from_numpy(X)
y_tensor = torch.from_numpy(y).unsqueeze(1)

# 4️⃣ Define a simple linear model
model = nn.Linear(10, 1)          # 10 inputs → 1 output
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.SGD(model.parameters(), lr=0.1)

# 5️⃣ Training loop (5 epochs)
for epoch in range(5):
    optimizer.zero_grad()
    logits = model(X_tensor)
    loss = criterion(logits, y_tensor)
    loss.backward()
    optimizer.step()
    print(f'Epoch {epoch+1}: loss = {loss.item():.4f}')
```

**Line‑by‑line explanation**

1. Import required libraries.  
2. Fix all random seeds (`seed = 42`) so every run starts from the same state.  
3. Enable deterministic cuDNN behavior; this removes nondeterministic GPU kernels.  
4. Generate a reproducible synthetic dataset with NumPy.  
5. Convert NumPy arrays to PyTorch tensors.  
6. Build a one‑layer linear model (`nn.Linear`).  
7. Choose binary cross‑entropy loss with logits.  
8. Use stochastic gradient descent with a fixed learning rate.  
9‑14. Standard training loop: zero gradients, forward pass, compute loss, back‑propagate, update weights, and print loss.

Running this script multiple times on the same machine yields identical loss values each epoch.

## Common mistakes
| Mistake | Why it breaks reproducibility | Fix |
|---------|------------------------------|-----|
| Forgetting to set **all** RNG seeds | Some libraries still produce random numbers | Set seeds for Python, NumPy, and the deep‑learning framework; also for GPU if used |
| Using `torch.backends.cudnn.benchmark = True` | cuDNN picks fastest (but nondeterministic) algorithm | Set `benchmark = False` and `deterministic = True` |
| Not pinning library versions | Minor updates can change default behaviours | Record exact versions (`pip freeze > requirements.txt`) or use Docker/conda env files |
| Relying on OS‑level randomness (e.g., file ordering) | Different file system order changes data loading | Explicitly sort file lists or use a fixed random split |
| Ignoring hardware differences (e.g., GPU vs CPU) | Floating‑point rounding may differ | Document hardware; optionally run on CPU for strict reproducibility |

## Key takeaways
- Reproducibility = **record + control** every factor that can affect results.  
- Set seeds, lock library versions, and use deterministic settings.  
- Write a short “reproducibility checklist” for each experiment.  
- Small oversights (like a missing seed) can cause large result variations.  

## Practice
1. **Seed test** – Modify the code above by removing the line `torch.backends.cudnn.deterministic = True`. Run the script twice on a GPU. Do the loss values match? Explain why or why not.  
2. **Environment capture** – Create a `requirements.txt` file for the script using `pip freeze`. Then, in a fresh virtual environment, install from that file and run the script. Verify that the output is identical.  
3. **Data split reproducibility** – Write a function that splits a NumPy dataset into train/validation sets using `np.random.shuffle`. Add a seed argument and demonstrate that calling the function with the same seed returns the same split each time.  

---