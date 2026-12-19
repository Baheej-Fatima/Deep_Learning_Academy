## Learning objectives
- Understand why internal covariate shift hurts training.  
- Explain what batch normalization (BN) does and where it is placed in a network.  
- Derive the BN transformation step‑by‑step.  
- Implement BN in PyTorch (or Keras) and interpret the code.  
- Identify common pitfalls when using BN.

## Introduction
When we train deep neural networks, each layer receives inputs that change as the earlier layers learn new weights. This continual shift of the input distribution is called **internal covariate shift**. It forces later layers to constantly re‑adjust, slowing down learning and requiring smaller learning rates. *Batch normalization* is a simple trick that stabilises these distributions, letting us train faster and often achieve better accuracy.

## Detailed explanation
1. **Collect statistics** – For a mini‑batch of size *m*, compute the mean and variance of each feature (channel) across the batch.  
2. **Normalize** – Subtract the mean and divide by the standard deviation, producing a zero‑mean, unit‑variance signal.  
3. **Scale & shift** – Introduce two learnable parameters, $\gamma$ (scale) and $\beta$ (shift), to let the network recover any needed representation.  

The operation is inserted **after** the linear (or convolution) step and **before** the non‑linearity (e.g., ReLU). Because the statistics are computed per batch, the layer is called *Batch* Normalization.

## Real‑life example
Think of a factory assembly line where each worker receives parts from the previous station. If the size of the parts keeps changing, every worker must constantly adjust their tools, slowing the line. Installing a **standardiser** at each station (measure the average size of incoming parts, resize them to a common size, then optionally stretch or shrink them a little) lets every worker work with predictable inputs. Batch normalization plays the same role for neural network layers.

## Math
For a given feature $x$ in a mini‑batch $\{x^{(1)},\dots,x^{(m)}\}$:

1. **Mean**  
   $$\mu = \frac{1}{m}\sum_{i=1}^{m} x^{(i)}$$
2. **Variance**  
   $$\sigma^{2} = \frac{1}{m}\sum_{i=1}^{m} \bigl(x^{(i)} - \mu\bigr)^{2}$$
3. **Normalize**  
   $$\hat{x}^{(i)} = \frac{x^{(i)} - \mu}{\sqrt{\sigma^{2} + \epsilon}}$$  
   $\epsilon$ is a tiny constant (e.g., $10^{-5}$) for numerical stability.
4. **Scale & shift**  
   $$y^{(i)} = \gamma \,\hat{x}^{(i)} + \beta$$  
   $\gamma$ and $\beta$ are learned during training; they have the same shape as $x$.

During inference we replace $\mu$ and $\sigma^{2}$ with running averages accumulated over training batches.

## Code
Below is a minimal PyTorch example that builds a two‑layer MLP with batch normalization.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# 1. Define a simple network
class Net(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(Net, self).__init__()
        # Linear layer 1
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        # BatchNorm applied to the hidden dimension
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        # Linear layer 2 (output)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        # a) Linear transformation
        x = self.fc1(x)
        # b) Batch normalization (before non‑linearity)
        x = self.bn1(x)
        # c) Non‑linear activation
        x = F.relu(x)
        # d) Final linear layer
        x = self.fc2(x)
        return x

# 2. Instantiate the model
model = Net(input_dim=20, hidden_dim=64, output_dim=10)

# 3. Dummy data: batch of 32 samples
batch = torch.randn(32, 20)          # shape (batch_size, input_dim)

# 4. Forward pass
logits = model(batch)                # shape (32, 10)

print(logits.shape)  # -> torch.Size([32, 10])
```

**Line‑by‑line explanation**

| Line | Meaning |
|------|---------|
| `self.fc1 = nn.Linear(...)` | Linear map $xW + b$. |
| `self.bn1 = nn.BatchNorm1d(hidden_dim)` | Creates BN for a 1‑D feature vector of length `hidden_dim`. |
| `x = self.fc1(x)` | Compute pre‑activation values. |
| `x = self.bn1(x)` | Apply the BN steps (mean/var, normalize, scale/shift). |
| `x = F.relu(x)` | Non‑linear activation; BN is placed **before** it. |
| `self.fc2 = nn.Linear(...)` | Output layer, no BN needed here. |
| `batch = torch.randn(32, 20)` | Random mini‑batch (size 32, 20 features). |
| `logits = model(batch)` | One forward pass; BN uses the batch statistics. |

During training, `self.bn1` updates its running mean/variance; during evaluation (`model.eval()`) it uses those stored values.

## Common mistakes
1. **Placing BN after the activation** – the statistics become less stable because ReLU zeroes out half the values.  
2. **Using very small batch sizes** – with $m < 4$ the estimated variance is noisy; consider `nn.GroupNorm` or `LayerNorm`.  
3. **Forgetting to set the model to `eval()`** at test time, which would incorrectly recompute batch statistics on a single sample.  
4. **Not learning $\gamma$ and $\beta`** – disabling them (e.g., `affine=False`) removes the network’s ability to recover the original representation.

## Key takeaways
- BN normalises each feature in a mini‑batch to zero mean and unit variance, then restores flexibility with learnable scale ($\gamma$) and shift ($\beta$).  
- It reduces internal covariate shift, allowing higher learning rates and faster convergence.  
- Insert BN **before** non‑linearities and **after** linear/convolutional layers.  
- Remember to switch to evaluation mode to use the running statistics.

## Practice
1. **Derivation**: Given a batch $[2, 4, 6]$, compute the BN output manually using $\gamma=1$, $\beta=0$, and $\epsilon=0$. Show each intermediate step.  
2. **Implementation**: Modify the code above to add a second batch‑norm layer after `fc2`. Run a forward pass and print the running mean of both BN layers.  
3. **Experiment**: Train a small CNN on MNIST with and without BN (same optimizer, learning rate). Plot training loss curves for the first 5 epochs and comment on the difference.