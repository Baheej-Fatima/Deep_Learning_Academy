## Learning objectives
- Understand why plain gradient descent can be slow or impractical.  
- Distinguish between **stochastic gradient descent (SGD)**, **mini‑batch gradient descent**, and **full‑batch gradient descent**.  
- Know how to choose a batch size and learning rate.  
- Be able to implement mini‑batch SGD in Python with NumPy/PyTorch.  

## Introduction
Training a neural network means repeatedly adjusting its weights so that the loss (error) gets smaller. The most common way to do this is **gradient descent**: compute the gradient of the loss with respect to the weights, then move the weights a little bit in the opposite direction.  
When the dataset is tiny, we can compute the gradient on the whole set each step (full‑batch). In real projects the data may contain millions of samples, making a full pass too expensive. This is where **variants** of gradient descent—SGD and mini‑batch—come in.

## Detailed explanation
1. **Full‑batch gradient descent**  
   - At each iteration we sum the gradients over *all* training examples.  
   - Pros: exact gradient, smooth convergence.  
   - Cons: very slow per iteration, needs the whole dataset in memory.

2. **Stochastic Gradient Descent (SGD)**  
   - Use **one** randomly chosen example to estimate the gradient.  
   - The update is noisy, so the loss wiggles, but we can make many cheap updates.  
   - Often converges faster in wall‑clock time, especially for large data.

3. **Mini‑batch gradient descent**  
   - Use a **small subset** (batch) of size $B$ (e.g., 32, 64, 128).  
   - Balances the stability of full‑batch with the speed of SGD.  
   - Enables vectorised operations on GPUs, because the batch can be processed in parallel.

**Why does noise help?**  
The noisy gradient can push the optimizer out of shallow local minima and explore the loss surface more broadly. However, too much noise (tiny batch) may prevent convergence; too little (large batch) may waste computation.

## Real‑life example
Imagine you are a chef preparing a huge pot of soup for a restaurant.  
- **Full‑batch**: You taste the entire pot every minute, decide how much salt to add, and stir. This takes a long time because you have to scoop the whole pot each time.  
- **SGD**: You take a single spoonful, taste it, add a pinch of salt, and repeat. You act quickly, but the flavor of one spoonful may not represent the whole pot, so you might over‑ or under‑season.  
- **Mini‑batch**: You take a small cup (say 5 % of the pot), taste, adjust, and stir. The cup gives a better sense of the overall flavor than a single spoonful, yet you still act fast.  

Just like the chef, we use mini‑batches to get a reliable estimate of the “flavor” (gradient) without waiting for the whole pot.

## Math
The loss over the whole training set $\mathcal{D}=\{(x_i,y_i)\}_{i=1}^N$ is  

$$
L(\theta)=\frac{1}{N}\sum_{i=1}^{N}\ell\big(f_\theta(x_i),y_i\big),
$$  

where $\theta$ are the model parameters and $\ell$ is the per‑sample loss (e.g., MSE or cross‑entropy).

- **Full‑batch update**  

$$
\theta_{t+1}= \theta_t - \eta \,\nabla_\theta L(\theta_t),
$$  

with learning rate $\eta$.

- **SGD update** (using a single random index $j$)  

$$
\theta_{t+1}= \theta_t - \eta \,\nabla_\theta \ell\big(f_{\theta_t}(x_j),y_j\big).
$$  

- **Mini‑batch update** (batch $\mathcal{B}_t$ of size $B$)  

$$
\theta_{t+1}= \theta_t - \eta \,\frac{1}{B}\sum_{i\in\mathcal{B}_t}\nabla_\theta \ell\big(f_{\theta_t}(x_i),y_i\big).
$$  

All symbols:
- $\theta_t$: parameters at iteration $t$  
- $\eta$: learning rate (step size)  
- $\nabla_\theta$: gradient w.r.t. $\theta$  
- $\mathcal{B}_t$: randomly sampled batch at iteration $t$  

## Code
Below is a minimal PyTorch example that trains a linear model on synthetic data using mini‑batch SGD.

```python
import torch               # 1. import PyTorch
torch.manual_seed(0)       # 2. reproducibility

# 3. Create a tiny dataset: y = 2x + 1 + noise
X = torch.randn(500, 1)    # 500 samples, 1 feature
y = 2 * X + 1 + 0.1 * torch.randn_like(X)

# 4. Define a simple linear model
model = torch.nn.Linear(1, 1)          # weight and bias
criterion = torch.nn.MSELoss()        # mean‑squared error
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)  # SGD optimizer

batch_size = 32
num_epochs = 5

# 5. Training loop
for epoch in range(num_epochs):
    # shuffle indices each epoch
    perm = torch.randperm(X.size(0))
    X_shuffled = X[perm]
    y_shuffled = y[perm]

    for i in range(0, X.size(0), batch_size):
        xb = X_shuffled[i:i+batch_size]   # mini‑batch inputs
        yb = y_shuffled[i:i+batch_size]   # mini‑batch targets

        pred = model(xb)                  # forward pass
        loss = criterion(pred, yb)        # compute loss

        optimizer.zero_grad()             # clear old gradients
        loss.backward()                   # back‑propagation
        optimizer.step()                  # parameter update

    print(f'Epoch {epoch+1}, loss = {loss.item():.4f}')
```

**Line‑by‑line explanation**

1. Import PyTorch.  
2. Fix the random seed so results are repeatable.  
3‑4. Generate synthetic data and define a one‑layer linear model with MSE loss.  
5. Create an SGD optimizer with learning rate $0.1$.  
6‑7. Set batch size and number of epochs.  
8‑9. Shuffle data each epoch to get different mini‑batches.  
10‑12. Slice a mini‑batch (`xb`, `yb`).  
13‑14. Forward pass and loss computation.  
15‑17. Standard PyTorch steps: zero gradients, back‑prop, and update weights.  
18. Print the loss of the last batch (just for monitoring).

## Common mistakes
| Mistake | Why it hurts | Fix |
|---------|--------------|-----|
| Using a **batch size of 1** for large datasets without momentum | Gradient is too noisy, may never converge | Increase batch size (e.g., 32‑256) or add momentum/Adam |
| Forgetting to **shuffle** each epoch | Model sees data in the same order → biased updates | Use `torch.randperm` or `DataLoader(shuffle=True)` |
| Setting a **learning rate too high** for small batches | Updates overshoot minima, loss diverges | Start with a small $\eta$ (0.01‑0.1) and scale down if loss spikes |
| Not calling `optimizer.zero_grad()` | Gradients accumulate, causing huge steps | Always zero gradients before `loss.backward()` |

## Key takeaways
- Full‑batch GD = exact but slow; SGD = fast but noisy; mini‑batch = practical compromise.  
- Batch size controls the trade‑off between gradient variance and computational efficiency.  
- Random shuffling each epoch is essential for unbiased gradient estimates.  
- Simple SGD works, but many projects use adaptive optimizers (Adam) built on the same mini‑batch principle.

## Practice
1. **Experiment**: Modify the code above to try batch sizes of 1, 8, 64, and 256. Plot loss vs. epoch for each and describe the differences.  
2. **Derivation**: Show that the expectation of the mini‑batch gradient equals the full‑batch gradient, i.e., $\mathbb{E}_{\mathcal{B}}[\frac{1}{B}\sum_{i\in\mathcal{B}}\nabla_\theta \ell_i]=\frac{1}{N}\sum_{i=1}^{N}\nabla_\theta \ell_i$.  
3. **Application**: Suppose you have 1 million images and a GPU that can hold 128 images at once. How would you set the batch size and learning rate for a first training run? Explain your reasoning.