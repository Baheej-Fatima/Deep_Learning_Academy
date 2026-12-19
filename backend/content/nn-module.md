## Learning objectives
- Understand what `nn.Module` is and why it is the building block of PyTorch models.  
- Learn how to create your own module by defining `__init__` and `forward`.  
- See how modules can be nested to build complex networks.  
- Identify common pitfalls when using `nn.Module`.  

## Introduction
In PyTorch, every neural network layer, loss function, or whole model is a subclass of `torch.nn.Module`.  
Think of a module as a **container** that holds parameters (weights, biases) and a **recipe** that tells PyTorch how to turn inputs into outputs.  
When you write `model = MyNet()`, you are actually creating an instance of a custom `nn.Module`.

## Detailed explanation
`nn.Module` provides three essential features:

1. **Parameter registration** – any `torch.nn.Parameter` or sub‑module assigned as an attribute is automatically added to the module’s parameter list.  
2. **`forward` method** – defines the computation performed on input data.  
3. **Utility methods** – `.parameters()`, `.to(device)`, `.eval()`, `.train()`, etc., which make training and deployment easier.

When you subclass `nn.Module`, you usually:

```python
class MyLayer(nn.Module):
    def __init__(self, ...):
        super().__init__()          # important: initialise the parent class
        # define layers or parameters here
    def forward(self, x):
        # compute and return the output
```

During a forward pass, PyTorch calls `model(x)`, which internally runs `model.forward(x)`.  
Because the parent class tracks all sub‑modules, calling `model.parameters()` returns every weight that needs to be optimized.

## Real‑life example
Imagine you are building a **spam‑filter** for an email service.  
Each email is first turned into a numeric vector (e.g., TF‑IDF).  
You might want a small network:

1. **Embedding layer** – learns a dense representation of words.  
2. **Linear classifier** – decides “spam” or “not spam”.

Both layers are `nn.Module`s. By nesting them inside a custom `SpamNet` (also an `nn.Module`), you create a single object that can be trained, saved, and loaded—just like a real product would be packaged for deployment.

## Math
For a simple linear layer inside a module:

$$
y = Wx + b
$$

- $x$ – input vector (size $n_{\text{in}}$)  
- $W$ – weight matrix (size $n_{\text{out}} \times n_{\text{in}}$)  
- $b$ – bias vector (size $n_{\text{out}}$)  
- $y$ – output vector (size $n_{\text{out}}$)

`nn.Module` stores $W$ and $b$ as `torch.nn.Parameter`s, so they are automatically updated by the optimizer.

## Code
```python
import torch
import torch.nn as nn

# 1️⃣ Define a custom module
class SimpleNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()                     # initialise the base class
        self.fc1 = nn.Linear(input_dim, hidden_dim)   # first linear layer
        self.relu = nn.ReLU()                  # activation function (also a Module)
        self.fc2 = nn.Linear(hidden_dim, output_dim)  # second linear layer

    def forward(self, x):
        # Pass data through the network step by step
        out = self.fc1(x)      # linear transformation
        out = self.relu(out)   # non‑linearity
        out = self.fc2(out)    # final linear transformation
        return out

# 2️⃣ Create an instance and test it
model = SimpleNet(input_dim=4, hidden_dim=10, output_dim=2)  # 4‑dim input, 2‑dim output
sample = torch.randn(3, 4)          # batch of 3 examples
logits = model(sample)              # forward pass (calls __call__ → forward)

print("Logits shape:", logits.shape)   # → torch.Size([3, 2])
```

**Line‑by‑line explanation**

| Line | Explanation |
|------|-------------|
| `import torch` | Imports the core PyTorch library. |
| `import torch.nn as nn` | Imports the neural‑network sub‑module and aliases it as `nn`. |
| `class SimpleNet(nn.Module):` | Declares a new module that inherits from `nn.Module`. |
| `def __init__(self, …):` | Constructor where we create sub‑layers. |
| `super().__init__()` | Calls the parent constructor so PyTorch can set up bookkeeping. |
| `self.fc1 = nn.Linear(...)` | First fully‑connected (linear) layer; automatically registers its weights. |
| `self.relu = nn.ReLU()` | ReLU activation; also a module (has no learnable parameters). |
| `self.fc2 = nn.Linear(...)` | Second linear layer. |
| `def forward(self, x):` | Defines how inputs flow through the layers. |
| `out = self.fc1(x)` | Multiply by $W_1$, add $b_1$. |
| `out = self.relu(out)` | Apply element‑wise ReLU: $\max(0, out)$. |
| `out = self.fc2(out)` | Multiply by $W_2$, add $b_2$. |
| `model = SimpleNet(...)` | Instantiates the network. |
| `sample = torch.randn(3, 4)` | Random batch of 3 vectors, each of length 4. |
| `logits = model(sample)` | Runs the forward pass; `model(sample)` calls `forward`. |
| `print(...)` | Shows the output shape (3 examples, 2 classes). |

## Common mistakes
1. **Forgetting `super().__init__()`** – the module will not register parameters, leading to empty `model.parameters()`.  
2. **Using plain Python functions instead of `nn.Module` for layers** – you lose automatic device handling and parameter tracking.  
3. **Modifying tensors in‑place inside `forward`** (e.g., `x += 1`) can break autograd; use out‑of‑place ops or `torch.clone()`.  
4. **Calling `.forward()` directly** – always use `model(x)`; the wrapper handles hooks, `eval()/train()` mode, etc.

## Key takeaways
- `nn.Module` is the universal container for any learnable component in PyTorch.  
- Subclass it, define `__init__` (layers/parameters) and `forward` (computation).  
- All sub‑modules and parameters become part of the parent automatically.  
- Proper inheritance (`super().__init__()`) and using `model(x)` are essential for correct behavior.

## Practice
1. **Create a module** `SquarePlus` that returns $x^2 + 1$ for any input tensor. Test it on a random tensor.  
2. **Build a two‑layer network** that maps a 2‑dim input to a 1‑dim output using `nn.Linear` and `nn.Tanh`. Print the total number of parameters.  
3. **Modify the `SimpleNet`** above to include a dropout layer (`nn.Dropout(p=0.5)`) after the ReLU. Verify that the dropout behaves differently in training vs. evaluation mode.