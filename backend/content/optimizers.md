## Learning objectives
- Understand why we need optimizers in training neural networks.  
- Identify the most common optimizers (SGD, Momentum, Adam).  
- Grasp the intuition behind learning rate, gradients, and parameter updates.  
- Write simple optimizer code in PyTorch and interpret each line.  
- Recognize typical pitfalls when using optimizers.

## Introduction
When we train a neural network we are trying to find the best set of weights $\mathbf{w}$ that minimize a loss function $L(\mathbf{w})$.  
The loss tells us how far the network’s predictions are from the true targets.  
An **optimizer** is an algorithm that tells us how to change the weights step‑by‑step so that the loss gets smaller.

Think of it like walking downhill on a foggy mountain: the loss surface is the terrain, the gradient points to the steepest uphill direction, and the optimizer decides how big a step to take and which direction to move.

## Detailed explanation
1. **Gradient** – The derivative $\nabla_{\mathbf{w}} L(\mathbf{w})$ tells us the slope of the loss with respect to each weight.  
2. **Learning rate $\eta$** – A scalar that scales the step size. Too large → overshoot; too small → very slow learning.  
3. **Update rule** – The core of an optimizer. For vanilla Stochastic Gradient Descent (SGD):
   $$\mathbf{w} \leftarrow \mathbf{w} - \eta \, \nabla_{\mathbf{w}} L(\mathbf{w})$$
4. **Momentum** – Adds a “velocity” term that remembers past gradients, helping to smooth out noisy updates:
   $$\mathbf{v} \leftarrow \beta \mathbf{v} + (1-\beta) \nabla_{\mathbf{w}} L(\mathbf{w})$$  
   $$\mathbf{w} \leftarrow \mathbf{w} - \eta \mathbf{v}$$  
   where $\beta \in [0,1)$ controls how much past gradients influence the current step.
5. **Adam** – Combines momentum with an adaptive learning rate for each weight:
   $$m_t = \beta_1 m_{t-1} + (1-\beta_1) \nabla_{\mathbf{w}} L(\mathbf{w})$$
   $$v_t = \beta_2 v_{t-1} + (1-\beta_2) (\nabla_{\mathbf{w}} L(\mathbf{w}))^2$$
   $$\hat{m}_t = \frac{m_t}{1-\beta_1^t},\qquad \hat{v}_t = \frac{v_t}{1-\beta_2^t}$$
   $$\mathbf{w} \leftarrow \mathbf{w} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t}+ \epsilon}$$  
   $\epsilon$ is a tiny constant to avoid division by zero.

## Real-life example
Imagine you are tuning the temperature of a home heating system to keep a room at 22 °C.  
- **Loss** = squared difference between current temperature and 22 °C.  
- **Gradient** tells you whether the room is too hot (negative gradient) or too cold (positive gradient).  
- **SGD** would adjust the thermostat by a fixed amount each minute.  
- **Momentum** remembers that the room has been getting colder for several minutes and makes a larger adjustment.  
- **Adam** would automatically increase the adjustment when the temperature changes quickly (large gradient) and decrease it when the system is already close to the target (small gradient).  

Just as a smart thermostat uses past temperature trends to avoid overshooting, modern optimizers use past gradients to reach the optimum faster and more reliably.

## Math
- **Loss function** (example): mean squared error  
  $$L(\mathbf{w}) = \frac{1}{N}\sum_{i=1}^{N} (y_i - \hat{y}_i)^2$$  
  where $y_i$ is the true label, $\hat{y}_i$ the network prediction.
- **Gradient**: vector of partial derivatives $\frac{\partial L}{\partial w_j}$ for each weight $w_j$.
- **Learning rate** $\eta$: a positive scalar (e.g., $0.01$).
- **Momentum coefficient** $\beta$: typical values $0.9$–$0.99$.
- **Adam hyper‑parameters**: $\beta_1=0.9$, $\beta_2=0.999$, $\epsilon=10^{-8}$.

All symbols are defined above; no heavy calculus is required for a first implementation.

## Code
```python
import torch
import torch.nn as nn
import torch.optim as optim

# 1. Simple linear model: y = w*x + b
model = nn.Linear(1, 1)               # creates weight w and bias b
criterion = nn.MSELoss()              # mean‑squared‑error loss

# 2. Choose an optimizer (here Adam)
optimizer = optim.Adam(model.parameters(), lr=0.01)

# 3. Dummy data: x = [[1], [2], [3]], y = [[2], [4], [6]]
x = torch.tensor([[1.], [2.], [3.]])
y = torch.tensor([[2.], [4.], [6.]])

# 4. Training loop (single epoch for illustration)
optimizer.zero_grad()                 # clear old gradients
pred = model(x)                       # forward pass: compute predictions
loss = criterion(pred, y)             # compute loss
loss.backward()                       # back‑prop: compute gradients
optimizer.step()                      # update w and b using Adam
print(f'Loss after one step: {loss.item():.4f}')
```
**Line‑by‑line explanation**
1. Import PyTorch modules.  
2. `nn.Linear` creates a model with one weight and one bias.  
3. `nn.MSELoss` defines the loss function.  
4. `optim.Adam` builds the Adam optimizer; `model.parameters()` tells it which tensors to update.  
5. Create a tiny dataset.  
6. `optimizer.zero_grad()` resets gradients from previous iterations.  
7. `model(x)` runs the forward pass.  
8. Compute the loss between predictions and true values.  
9. `loss.backward()` calculates $\nabla_{\mathbf{w}} L$.  
10. `optimizer.step()` applies Adam’s update rule to the parameters.  

Running this script prints a loss that drops after the single update, showing the optimizer in action.

## Common mistakes
| Mistake | Why it hurts | Fix |
|---------|--------------|-----|
| Learning rate too high | Parameters jump over minima → loss diverges | Start with $10^{-3}$ (Adam) or $10^{-2}$ (SGD) and adjust. |
| Forgetting `optimizer.zero_grad()` | Gradients accumulate → updates become too large | Call `zero_grad()` each iteration. |
| Using default Adam for very small datasets | Adam’s adaptive steps may over‑fit | Switch to SGD with momentum or reduce `lr`. |
| Not shuffling data | Model sees same order each epoch → biased updates | Use a `DataLoader` with `shuffle=True`. |

## Key takeaways
- Optimizers turn gradients into concrete weight updates.  
- Learning rate controls step size; momentum smooths noisy updates; Adam adapts per‑parameter learning rates.  
- PyTorch (or Keras) provides ready‑made optimizer classes; you only need to choose hyper‑parameters wisely.  
- Common bugs are usually about learning‑rate choice or forgetting to clear gradients.

## Practice
1. **Experiment**: Replace `optim.Adam` with `optim.SGD` (add `momentum=0.9`). Run the script for 100 epochs and plot the loss curve. Which optimizer converges faster?
2. **Learning‑rate sweep**: Write a loop that trains the same model with learning rates `[0.001, 0.01, 0.1]` using Adam. Record the final loss for each. What do you observe?
3. **Custom update**: Implement vanilla SGD manually (without `optimizer.step()`) by accessing `model.parameters()` and updating `param.data -= lr * param.grad`. Verify that the loss after one step matches the built‑in optimizer.