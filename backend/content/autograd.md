## Learning objectives
- Understand what **autograd** (automatic differentiation) is and why it matters in deep learning.  
- Learn how gradients are computed automatically by a framework.  
- See a concrete real‑world scenario where autograd saves time and effort.  
- Follow the basic mathematics behind the chain rule used by autograd.  
- Write a tiny PyTorch program that uses autograd and explain each line.  
- Identify common pitfalls when using autograd.  
- Practice the concept with three short exercises.

## Introduction
When training a neural network we need the **gradient** of a loss function with respect to every weight.  
Traditionally we would derive these gradients by hand, write the formulas, and code them ourselves.  
That quickly becomes error‑prone and impossible for large models.  

**Autograd** (short for *automatic differentiation*) is a feature of modern deep‑learning libraries that does this work for us: it records the operations you perform on tensors and, when you ask, it automatically computes the required derivatives.

## Detailed explanation
1. **Tensor creation** – you start with tensors that have `requires_grad=True`.  
2. **Forward pass** – you perform ordinary arithmetic (matrix multiply, ReLU, etc.). The library builds a **computation graph** where each node is an operation and edges carry tensors.  
3. **Backward pass** – calling `.backward()` on a scalar loss triggers a reverse‑mode traversal of the graph, applying the **chain rule** to obtain gradients for every tensor that requires them.  
4. **Gradient storage** – each tensor now has a `.grad` attribute containing its gradient.

The key idea: you never write the derivative formulas; the framework does it by chaining simple local derivatives.

## Real‑life example
Imagine you are a **logistics company** that wants to predict delivery times from historical data.  
You build a small neural network that takes features like distance, traffic, and weather, and outputs a predicted time.  

Without autograd you would have to:
- Derive the gradient of the loss (e.g., mean squared error) with respect to every weight in every hidden layer.
- Code those derivatives manually, test them, and debug mistakes.

With autograd, you simply define the model, compute the loss, call `loss.backward()`, and the library tells you how to adjust each weight.  
You can iterate quickly, try deeper networks, and focus on the business problem (improving delivery estimates) instead of tedious calculus.

## Math
Training uses **gradient descent** on a loss $L(\mathbf{w})$ where $\mathbf{w}$ are all model parameters.

The chain rule for two composed functions $z = f(y)$ and $y = g(x)$ is  

$$
\frac{dz}{dx} = \frac{dz}{dy}\cdot\frac{dy}{dx}.
$$  

In a neural network, the loss is a composition of many such functions (layers, activations, etc.).  
Reverse‑mode autodiff (what autograd implements) computes  

$$
\frac{\partial L}{\partial w_i} = \sum_{k} \frac{\partial L}{\partial a_k}\frac{\partial a_k}{\partial w_i},
$$  

where $a_k$ are intermediate activations that depend on $w_i$.  
The framework automatically evaluates each local derivative (e.g., derivative of ReLU is 0 or 1) and multiplies them according to the chain rule.

## Code
```python
import torch                     # 1️⃣ import PyTorch

# 2️⃣ Create tensors with gradient tracking
x = torch.tensor([2.0, 3.0], requires_grad=True)   # input features
w = torch.tensor([0.5, -0.4], requires_grad=True) # weights
b = torch.tensor(0.1, requires_grad=True)         # bias

# 3️⃣ Forward pass: linear model + simple loss
y_pred = (x * w).sum() + b          # ŷ = w·x + b
target = torch.tensor(1.0)          # true value
loss = (y_pred - target) ** 2       # MSE loss (scalar)

# 4️⃣ Backward pass: compute gradients
loss.backward()                     # autograd traverses the graph

# 5️⃣ Inspect gradients
print('∂L/∂w =', w.grad)            # gradient for each weight
print('∂L/∂b =', b.grad)            # gradient for bias
```
**Line‑by‑line explanation**

1. Import the PyTorch library.  
2. `requires_grad=True` tells PyTorch to track operations on these tensors.  
3. Compute the predicted output `y_pred` (a simple linear model) and the mean‑squared error loss.  
4. `loss.backward()` triggers the reverse‑mode autodiff; gradients are stored in `.grad`.  
5. Print the gradients; they tell us how to change `w` and `b` to reduce the loss.

## Common mistakes
| Mistake | Why it happens | Fix |
|---------|----------------|-----|
| Forgetting `requires_grad=True` | Autograd only tracks tensors that request it. | Set the flag when creating parameters or use `nn.Parameter`. |
| Calling `.backward()` on a non‑scalar tensor | Autograd needs a single scalar to start backprop. | Use `loss.mean()` or specify `gradient` argument. |
| Not zeroing gradients between steps | Gradients accumulate by default. | Call `optimizer.zero_grad()` or `tensor.grad.zero_()` each iteration. |
| Modifying a tensor in‑place after it was used in the graph | Breaks the computation graph. | Use out‑of‑place operations or detach when needed. |

## Key takeaways
- Autograd records the forward computation and automatically applies the chain rule during the backward pass.  
- It eliminates manual derivative derivation, making deep‑learning experimentation fast and reliable.  
- Always enable gradient tracking for parameters, zero gradients each step, and work with scalar losses.  

## Practice
1. **Simple scalar**: Create two tensors `a` and `b` with `requires_grad=True`. Compute `c = a**3 + 2*b`. Call `c.backward()` and print `a.grad` and `b.grad`. Verify the gradients match the analytical derivatives $3a^2$ and $2$.  
2. **Linear regression**: Using PyTorch, implement one step of gradient descent for a single‑feature linear regression (model $y = wx + b$) on a tiny dataset of three points. Print the updated `w` and `b`.  
3. **Gradient check**: For the function $f(x) = \sin(x) \cdot \exp(x)$, compute the gradient at $x=0.5$ with autograd and compare it to a finite‑difference approximation (e.g., $(f(x+ε)-f(x-ε))/(2ε)$ with $ε=1e-5$). Explain any discrepancy.