## Learning objectives
- Write functions and classes
- Understand `__init__` and methods (preparation for PyTorch's `nn.Module`)

## Introduction
A function gives a name to a task. A class groups data and the actions that work on that data.

## Analogy
A function is a recipe. A class is a whole kitchen: it holds the ingredients (data) and the recipes (methods).

## Real-life example
A food delivery app has a `Restaurant` class (name, menu) with methods such as `add_item()` and `total_price()`. Every restaurant is an object built from the same blueprint, and PyTorch layers work the same way.

## Code
```python
def scale(x, factor=2):
    return x * factor

class Neuron:
    def __init__(self, weight, bias):
        self.weight = weight
        self.bias = bias
    def forward(self, x):
        return self.weight * x + self.bias

n = Neuron(0.5, 1.0)
print(scale(3), n.forward(4))   # 6 3.0
```
Line by line: `__init__` runs when the object is created. `self` refers to that object. `forward` computes the output. PyTorch models are classes built exactly like this.

## Common mistakes
- Forgetting `self` in a method definition.
- Using mutable default arguments (for example `def f(x=[])`).

## Key takeaways
Every PyTorch model is a class: layers are created in `__init__` and the calculation lives in `forward`.

## Practice
1. Add a `__repr__` method to `Neuron`.
2. Write a `Counter` class with an `increment()` method.
