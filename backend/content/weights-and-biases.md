## Learning objectives
- Understand what **weights** and **biases** are in a neural network.  
- See how they control the network’s predictions.  
- Learn the simple mathematics behind a single neuron.  
- Write a tiny neural‑network layer in Python and inspect its parameters.  
- Identify common pitfalls when initializing or updating weights and biases.

## Introduction
When you hear “neural network”, picture a web of tiny calculators called **neurons**. Each neuron receives numbers, mixes them together, adds a constant, and then decides what to output. The numbers it uses to mix the inputs are the **weights**, and the constant it adds is the **bias**. Together they are the *learnable parameters* – the knobs the network turns during training to get better at a task.

## Detailed explanation
1. **Input vector** – a list of features, e.g., pixel intensities, sensor readings, etc.  
2. **Weight vector** – same length as the input; each weight tells the neuron how important the corresponding input is.  
3. **Bias** – a single scalar that shifts the neuron's activation up or down, allowing it to fire even when all inputs are zero.  
4. **Linear combination** – the neuron first computes a weighted sum of inputs plus the bias:  

$$
z = \sum_{i=1}^{n} w_i x_i + b = \mathbf{w}^\top \mathbf{x} + b
$$  

5. **Activation function** – a non‑linear function (e.g., ReLU, sigmoid) applied to $z$ to produce the final output $a = \sigma(z)$.  

The network learns by adjusting $w_i$ and $b$ so that $a$ matches the desired target.

## Real-life example
Imagine a **smart thermostat** that decides whether to turn the heating on. Its inputs could be:

- Current temperature ($x_1$)  
- Outside temperature ($x_2$)  
- Time of day ($x_3$)

The thermostat assigns a weight to each input: a high weight for current temperature, a smaller weight for outside temperature, and perhaps a negative weight for late night (when you prefer cooler rooms). The bias represents a baseline tendency to heat regardless of inputs (e.g., always keep a minimum warmth). By learning the right weights and bias from past comfort data, the thermostat can automatically keep you comfortable while saving energy.

## Math
For a single neuron with three inputs:

$$
z = w_1 x_1 + w_2 x_2 + w_3 x_3 + b
$$  

- $x_i$: input feature $i$  
- $w_i$: weight for feature $i$ (learned)  
- $b$: bias (learned)  
- $z$: raw score before activation  

If we use the **sigmoid** activation $\sigma(z)=\frac{1}{1+e^{-z}}$, the output $a$ lies in $(0,1)$ and can be interpreted as a probability.

## Code
Below is a minimal PyTorch example that creates one neuron, shows its weights/bias, and runs a forward pass.

```python
import torch               # import PyTorch
import torch.nn as nn      # neural‑network building blocks

# 1️⃣ Define a single linear layer (no activation yet)
layer = nn.Linear(in_features=3, out_features=1)   # 3 inputs → 1 output

# 2️⃣ Inspect initial weights and bias
print("Initial weights:", layer.weight)   # shape: [1, 3]
print("Initial bias:", layer.bias)       # shape: [1]

# 3️⃣ Dummy input: batch of 2 samples, each with 3 features
x = torch.tensor([[20.0, -5.0, 8.0],      # sample 1
                  [15.0, -3.0, 6.0]])     # sample 2

# 4️⃣ Forward pass: compute z = x·wᵀ + b
z = layer(x)
print("Linear output (z):", z)

# 5️⃣ Apply sigmoid activation
a = torch.sigmoid(z)
print("After sigmoid (a):", a)
```

**Line‑by‑line explanation**

1. Import PyTorch and its neural‑network module.  
2. `nn.Linear` creates a layer with a weight matrix of shape `(out_features, in_features)` and a bias vector of length `out_features`.  
3. Print the randomly initialized weights and bias.  
4. Create a tensor `x` containing two example input vectors (e.g., temperature data).  
5. Call the layer on `x`; PyTorch automatically computes $\mathbf{x}\mathbf{W}^\top + \mathbf{b}$.  
6. Apply the sigmoid function to obtain probabilities.

## Common mistakes
| Mistake | Why it hurts | Fix |
|---------|--------------|-----|
| **All weights = 0** | The neuron outputs the same value for every input → no learning signal. | Use random initialization (e.g., Xavier/He). |
| **Bias omitted** | Model may struggle to fit data that isn’t centered at zero. | Include a bias term (default in most libraries). |
| **Too large initial weights** | Causes exploding activations, especially with deep nets. | Scale initialization to the layer size. |
| **Forgetting to set `requires_grad=True`** (in PyTorch) | Gradients won’t be computed → weights never update. | Ensure parameters are leaf tensors with gradients enabled. |

## Key takeaways
- **Weights** scale each input; **bias** shifts the result.  
- Together they form the linear part of a neuron: $z = \mathbf{w}^\top\mathbf{x}+b$.  
- Learning means finding the right $w_i$ and $b$ that minimize prediction error.  
- Proper initialization and inclusion of bias are essential for successful training.

## Practice
1. **Manual calculation**:  
   Given $\mathbf{x} = [2, -1]$, $\mathbf{w} = [0.5, -0.3]$, and $b = 0.1$, compute $z$ and the sigmoid output $a$.  

2. **Python experiment**:  
   Using the code above, change the initialization to `nn.Linear(..., bias=False)`. Run the forward pass and observe the difference. Explain in a sentence why the output changed.  

3. **Conceptual question**:  
   If you double all weights but also double the bias, how does the neuron's decision boundary change? Write a short answer.