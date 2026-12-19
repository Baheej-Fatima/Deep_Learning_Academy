## Learning objectives
- Understand what **backpropagation** does in a neural network.  
- Follow the forward‑pass → loss → backward‑pass sequence step by step.  
- See how gradients are computed using the chain rule.  
- Write a tiny network and run backpropagation with PyTorch.  
- Identify common pitfalls when implementing or debugging backpropagation.

## Introduction
Training a neural network means **adjusting its weights** so that its predictions become more accurate.  
The only way to know *how* to change each weight is to ask: *If I change this weight a little, how will the loss change?*  
Backpropagation is the algorithm that answers that question efficiently for every weight in the network.

## Detailed explanation
1. **Forward pass** – Input data moves through each layer, producing an output (the prediction).  
2. **Loss computation** – Compare the prediction to the true label using a loss function (e.g., mean‑squared error).  
3. **Backward pass** – Starting from the loss, propagate “error signals” backward through the network, computing the **gradient** of the loss with respect to each weight.  
4. **Weight update** – Use the gradients (often with SGD) to move each weight a small step opposite the gradient direction.

The key mathematical tool is the **chain rule**: if a loss $L$ depends on an intermediate variable $a$, which itself depends on $b$, then  

$$\frac{\partial L}{\partial b}= \frac{\partial L}{\partial a}\frac{\partial a}{\partial b}.$$

By applying the chain rule layer‑by‑layer, we can express the gradient of the loss w.r.t. any weight as a product of simple partial derivatives that are already computed during the forward pass.

## Real‑life example
Imagine a **factory robot** that picks up objects and places them on a conveyor belt.  
The robot’s arm is controlled by a small neural network that decides how far to move each joint.  
If the robot drops an object, the system records a **penalty** (the loss).  
Backpropagation tells the robot *exactly* how much each joint’s command contributed to the drop, so it can slightly adjust the commands for the next attempt.  
Just as a human learns from mistakes by reflecting on each step, the robot uses backpropagation to improve its movements.

## Math
Consider a single neuron with input $x$, weight $w$, bias $b$, activation $\sigma$, and output $\hat{y}$:

\[
z = w x + b,\qquad \hat{y}= \sigma(z)
\]

For a squared‑error loss $L = \frac12(\hat{y}-y)^2$ (where $y$ is the target), the gradient w.r.t. $w$ is:

\[
\frac{\partial L}{\partial w}= \frac{\partial L}{\partial \hat{y}}\frac{\partial \hat{y}}{\partial z}\frac{\partial z}{\partial w}
\]

where  

- $\displaystyle \frac{\partial L}{\partial \hat{y}} = \hat{y}-y$  
- $\displaystyle \frac{\partial \hat{y}}{\partial z}= \sigma'(z)$ (derivative of the activation)  
- $\displaystyle \frac{\partial z}{\partial w}= x$

Thus  

\[
\boxed{\frac{\partial L}{\partial w}= (\hat{y}-y)\,\sigma'(z)\,x}
\]

The same pattern repeats for every weight in deeper layers.

## Code
Below is a minimal PyTorch example that builds a two‑layer network, runs a forward pass, computes loss, and performs backpropagation.

```python
import torch
import torch.nn as nn
import torch.optim as optim

# 1. Define a tiny network
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(2, 3)   # 2 inputs → 3 hidden units
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(3, 1)   # 3 hidden → 1 output

    def forward(self, x):
        x = self.fc1(x)      # linear step
        x = self.relu(x)     # activation
        x = self.fc2(x)      # final linear step
        return x

net = Net()

# 2. Dummy data: two features, one target
x = torch.tensor([[0.5, -1.2]], dtype=torch.float32)   # shape (1,2)
y = torch.tensor([[0.3]], dtype=torch.float32)        # shape (1,1)

# 3. Loss function and optimizer
criterion = nn.MSELoss()               # mean‑squared error
optimizer = optim.SGD(net.parameters(), lr=0.01)

# 4. Forward pass
pred = net(x)                          # network prediction
loss = criterion(pred, y)              # compute loss
print('Loss before:', loss.item())

# 5. Backward pass
optimizer.zero_grad()                  # clear old gradients
loss.backward()                        # compute ∂L/∂w for every weight
optimizer.step()                       # update weights

# 6. New loss after one update
pred2 = net(x)
loss2 = criterion(pred2, y)
print('Loss after:', loss2.item())
```

*Line‑by‑line*  
1‑2: Import PyTorch modules.  
4‑9: Define a network with one hidden layer and ReLU activation.  
12‑13: Create a single training example (`x`) and its true label (`y`).  
16‑17: Choose MSE loss and stochastic gradient descent (learning rate 0.01).  
20‑21: Compute the prediction and loss.  
24: Zero out any previously stored gradients (important!).  
25: `loss.backward()` triggers backpropagation; gradients are stored in each parameter’s `.grad`.  
26: `optimizer.step()` updates every weight using the stored gradients.  
29‑31: Show that the loss decreased after one step.

## Common mistakes
| Mistake | Why it hurts | Fix |
|---------|--------------|-----|
| Forgetting `optimizer.zero_grad()` | Gradients accumulate, leading to wildly large updates. | Call `zero_grad()` each iteration. |
| Using the wrong activation derivative | The chain rule uses the *derivative* of the activation; using the activation itself yields incorrect gradients. | Ensure you use `ReLU` → gradient is 0 or 1, `Sigmoid` → $\sigma(z)(1-\sigma(z))$, etc. |
| Mixing up dimensions (e.g., broadcasting) | Produces shape mismatches or silent broadcasting errors, giving wrong gradients. | Verify tensor shapes; use `.view()` or `.reshape()` when needed. |
| Learning rate too high | Updates overshoot minima, loss may diverge. | Start with a small LR (e.g., 0.01) and adjust. |

## Key takeaways
- Backpropagation computes **exact gradients** for every weight by repeatedly applying the chain rule from the loss back to the inputs.  
- The algorithm is efficient because each intermediate value computed in the forward pass is reused in the backward pass.  
- Modern libraries (PyTorch, TensorFlow, etc.) automate the gradient calculations; you only need to define the forward computation and call `backward()`.  
- Understanding the math helps you debug, choose proper activations, and design custom layers.

## Practice
1. **Manual gradient**: For a single neuron with $\sigma(z)=\text{sigmoid}(z)$, input $x=2$, weight $w=0.5$, bias $b=0$, and target $y=1$, compute $\frac{\partial L}{\partial w}$ by hand using the formulas above.  
2. **Code tweak**: Modify the code to use `nn.Tanh()` instead of `ReLU`. Run a few epochs and plot the loss curve. Explain any difference you observe.  
3. **Debugging**: Run the provided script but deliberately omit `optimizer.zero_grad()`. Observe the loss values over 5 iterations and write a short paragraph describing what happened and why.