## Learning objectives
- Understand why activation functions are needed in neural networks.  
- Identify the most common activation functions and their properties.  
- Be able to compute the output of a neuron using an activation function.  
- Write simple Python code that applies activation functions in a network.  

## Introduction
A neural network is a stack of **layers** made of **neurons**. Each neuron receives numbers, does a weighted sum, adds a bias, and then passes the result through an **activation function**. Without this non‑linear step the whole network would behave like a single linear model, no matter how many layers we stack.

## Detailed explanation
1. **Linear part** – For a neuron we compute  
   $$z = \mathbf{w}^\top \mathbf{x} + b$$  
   where $\mathbf{x}$ is the input vector, $\mathbf{w}$ the weight vector, and $b$ the bias.  
2. **Non‑linear part** – The activation function $a(\cdot)$ transforms $z$ into the neuron's output:  
   $$\text{output} = a(z)$$  
   This non‑linearity lets the network learn complex patterns such as curves, edges, or language rules.  

Common activation functions:

| Name | Formula | Range | Typical use |
|------|---------|-------|-------------|
| **Sigmoid** | $a(z)=\frac{1}{1+e^{-z}}$ | $(0,1)$ | Binary classification output layer |
| **Tanh** | $a(z)=\tanh(z)=\frac{e^{z}-e^{-z}}{e^{z}+e^{-z}}$ | $(-1,1)$ | Hidden layers when centered output helps |
| **ReLU** | $a(z)=\max(0, z)$ | $[0,\infty)$ | Most hidden layers in modern deep nets |
| **Leaky ReLU** | $a(z)=\begin{cases}z & z\ge 0\\ \alpha z & z<0\end{cases}$ (usually $\alpha=0.01$) | $(-\infty,\infty)$ | Mitigates “dead ReLU” problem |
| **Softmax** | $a_i(z)=\frac{e^{z_i}}{\sum_j e^{z_j}}$ | $(0,1)$, sums to 1 | Multi‑class classification output layer |

## Real‑life example
Imagine a **spam filter** that looks at an email’s features (e.g., number of links, presence of certain words).  
- The first layer linearly combines these features.  
- If we stopped there, the model could only draw a straight line to separate “spam” from “not spam”.  
- By applying a ReLU activation, the model can create a **piecewise linear** decision surface, allowing it to capture “if many links **and** many suspicious words, then spam”.  
Thus, activation functions give the filter the flexibility to make nuanced decisions, just like a human would.

## Math
Consider a single neuron with two inputs $x_1, x_2$, weights $w_1, w_2$, bias $b$, and ReLU activation.

1. Linear combination:  
   $$z = w_1 x_1 + w_2 x_2 + b$$  
2. ReLU output:  
   $$a(z) = \max(0, z)$$  

If $w_1=0.5$, $w_2=-0.3$, $b=0.1$, $x_1=2$, $x_2=4$:

- $z = 0.5\cdot2 + (-0.3)\cdot4 + 0.1 = 1.0 - 1.2 + 0.1 = -0.1$  
- $a(z) = \max(0, -0.1) = 0$  

The neuron outputs zero because the linear part was negative and ReLU clips it to zero.

## Code
```python
import numpy as np

def relu(z):
    """ReLU activation: max(0, z) applied element‑wise."""
    return np.maximum(0, z)

# Example inputs
x = np.array([2.0, 4.0])          # x1, x2
w = np.array([0.5, -0.3])         # w1, w2
b = 0.1                           # bias

# 1. Linear combination
z = np.dot(w, x) + b              # dot product + bias
print("z =", z)                  # should be -0.1

# 2. Apply ReLU
a = relu(z)
print("ReLU output =", a)        # should be 0.0
```
*Line by line*:  
- Import NumPy for vector operations.  
- Define `relu` that uses `np.maximum` to apply the function element‑wise.  
- Set up the input vector `x`, weight vector `w`, and bias `b`.  
- Compute the linear part `z` with `np.dot`.  
- Print `z` to see the raw value.  
- Pass `z` through `relu` and print the final neuron output.

## Common mistakes
1. **Using sigmoid in hidden layers** – leads to vanishing gradients, slowing training.  
2. **Forgetting to vectorise** – applying a Python `for` loop instead of NumPy operations makes code slow.  
3. **Mixing up softmax with sigmoid** – softmax is for multi‑class outputs; sigmoid is for binary.  
4. **Ignoring the bias term** – omitting `b` reduces model flexibility.  

## Key takeaways
- Activation functions introduce non‑linearity, enabling deep networks to model complex relationships.  
- ReLU is the default for hidden layers because it is simple and works well in practice.  
- Choose the activation that matches the problem: sigmoid/softmax for output probabilities, ReLU/Leaky ReLU for hidden layers.  

## Practice
1. **Compute manually**: For a neuron with $w=[-1, 2]$, $b=0.5$, input $x=[3, -1]$, and tanh activation, find the output.  
2. **Code experiment**: Modify the Python snippet to use the sigmoid activation (`1/(1+np.exp(-z))`). What output do you get for the same $z$?  
3. **Concept question**: Explain why stacking multiple linear layers without an activation function is equivalent to a single linear layer.