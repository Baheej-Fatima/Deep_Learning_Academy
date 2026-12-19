## Learning objectives
- Understand why neural networks over‑fit and how regularization combats it.  
- Explain L1, L2, and dropout regularization concepts.  
- Derive the simple loss modification for L2 regularization.  
- Implement dropout in a small PyTorch model.  
- Identify common pitfalls when using regularization techniques.

## Introduction
When a neural network learns too well from the training data, it may memorize noise instead of the underlying pattern. This phenomenon is called **over‑fitting**. Regularization adds a “penalty” that discourages the model from becoming overly complex, helping it generalize to new, unseen data.

## Detailed explanation
1. **Why regularize?**  
   - A model with many parameters can fit any training set, but the fitted function may be wiggly and unstable.  
   - Regularization nudges the optimizer toward smoother, simpler solutions.

2. **L2 regularization (weight decay).**  
   - Adds the squared magnitude of all weights to the loss.  
   - Intuitively, it “shrinks” weights toward zero, preventing any single weight from dominating.

3. **L1 regularization.**  
   - Adds the absolute value of weights to the loss.  
   - Encourages sparsity: many weights become exactly zero, which can be useful for feature selection.

4. **Dropout.**  
   - During training, randomly *drop* (set to zero) a fraction of neurons in a layer for each mini‑batch.  
   - The network cannot rely on any single neuron, so it learns redundant, robust representations.  
   - At test time, all neurons are kept, but their outputs are scaled to match the expected activation during training.

## Real‑life example
Imagine you are training a spam‑filter for email. Your dataset contains thousands of emails, but only a few hundred are labeled as spam. If the model memorizes the exact wording of those few spam messages (over‑fits), it will fail on new spam that uses slightly different phrasing. Adding dropout is like forcing the filter to decide “spam” based on many different cues (sender, subject length, presence of certain keywords) rather than relying on a single phrase. This makes the filter robust to new spam tactics.

## Math
The ordinary training loss (e.g., cross‑entropy) is denoted $L_{\text{data}}(\theta)$, where $\theta$ are the model parameters (weights and biases).  

- **L2 regularization** adds a penalty term:
$$
L(\theta) = L_{\text{data}}(\theta) + \lambda \sum_{i} w_i^{2},
$$
where $w_i$ are the individual weight elements and $\lambda>0$ controls the strength of regularization.  

- **L1 regularization** uses absolute values:
$$
L(\theta) = L_{\text{data}}(\theta) + \lambda \sum_{i} |w_i|.
$$  

- **Dropout** does not change the loss formula directly. For a layer output $\mathbf{h}$ and dropout mask $\mathbf{m}\sim\text{Bernoulli}(p)$ (probability $p$ of keeping a unit), the training forward pass is:
$$
\tilde{\mathbf{h}} = \frac{\mathbf{m}\odot \mathbf{h}}{p},
$$
where $\odot$ denotes element‑wise multiplication and division by $p$ keeps the expected activation unchanged.

## Code
Below is a minimal PyTorch example that trains a two‑layer MLP on the Iris dataset with dropout and L2 weight decay.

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
    X, y, test_size=0.2, random_state=42, stratify=y)

X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
X_val   = torch.tensor(X_val,   dtype=torch.float32)
y_val   = torch.tensor(y_val,   dtype=torch.long)

# 2️⃣ Define a simple model with dropout
class MLP(nn.Module):
    def __init__(self, dropout_p=0.5):
        super().__init__()
        self.fc1 = nn.Linear(4, 64)
        self.dropout = nn.Dropout(p=dropout_p)   # ← dropout layer
        self.fc2 = nn.Linear(64, 3)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)          # applied only during training
        x = self.fc2(x)
        return x

model = MLP(dropout_p=0.3)

# 3️⃣ Optimizer with L2 weight decay (λ = 1e-4)
optimizer = optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)

criterion = nn.CrossEntropyLoss()

# 4️⃣ Training loop (one epoch for brevity)
model.train()
optimizer.zero_grad()
logits = model(X_train)
loss = criterion(logits, y_train)   # loss already includes L2 term via weight_decay
loss.backward()
optimizer.step()

# 5️⃣ Evaluation (model.eval disables dropout)
model.eval()
with torch.no_grad():
    val_logits = model(X_val)
    val_pred = val_logits.argmax(dim=1)
    accuracy = (val_pred == y_val).float().mean()
print(f'Validation accuracy: {accuracy:.2%}')
```

**Line‑by‑line notes**
- `StandardScaler` normalizes features – important for stable training.  
- `nn.Dropout(p)` creates a mask that zeroes each unit with probability `1‑p`.  
- `weight_decay` in the Adam optimizer implements L2 regularization automatically.  
- `model.train()` enables dropout; `model.eval()` disables it for inference.

## Common mistakes
1. **Forgetting to disable dropout at test time** – leads to lower accuracy because activations are still randomly zeroed.  
2. **Using too large a dropout rate (e.g., >0.8)** – the network may not learn anything useful.  
3. **Applying L1/L2 to bias terms** – usually unnecessary and can hurt performance.  
4. **Setting `weight_decay` and also adding a manual L2 term** – double‑penalizes weights.

## Key takeaways
- Regularization prevents over‑fitting by penalizing large or unnecessary parameters.  
- L2 (weight decay) shrinks weights smoothly; L1 creates sparsity.  
- Dropout randomly removes neurons during training, forcing the network to build redundant, robust features.  
- Properly tune the regularization strength (`λ` or dropout probability) – a small amount often yields the biggest gain.

## Practice
1. **Experiment**: Train the same MLP without dropout and with dropout rates 0.2, 0.5, 0.8. Plot validation accuracy vs. dropout rate. What rate works best?  
2. **L1 vs. L2**: Modify the optimizer to use `torch.optim.SGD` with `weight_decay=0` and add a manual L1 penalty to the loss. Compare the number of near‑zero weights after training.  
3. **Dropout placement**: Move the dropout layer to after the second linear layer (`fc2`) instead of after `fc1`. Retrain and observe any change in validation performance. Explain why the placement matters.