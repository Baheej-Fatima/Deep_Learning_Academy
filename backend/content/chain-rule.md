## Learning objectives
- Apply the chain rule
- Understand that backpropagation is built on it

## Introduction
A network is a function inside a function. The chain rule tells you how to differentiate such nested functions.

## Analogy
Think of a chain of gears: if the first gear turns 2 times faster and the second turns 3 times faster, the total speed-up is 6 times. Derivatives multiply in the same way.

## Real-life example
Outside temperature changes your AC power, and AC power changes your electricity bill. The effect of temperature on the bill is (effect on power) x (effect of power on bill).

## Math
If `y = f(u)` and `u = g(x)` then `dy/dx = dy/du * du/dx`.
Example: `y = (3x + 1)^2`. Let `u = 3x + 1`, so `dy/du = 2u` and `du/dx = 3`, which gives `dy/dx = 6(3x + 1)`. At `x = 1` this is `24`.

## Code
```python
def y(x): return (3 * x + 1) ** 2
x, h = 1.0, 1e-4
print((y(x + h) - y(x)) / h)   # about 24.0
print(6 * (3 * x + 1))         # 24.0
```
Line by line: the first print is the numerical slope and the second is the chain rule formula. They are almost equal.

## Common mistakes
- Forgetting to multiply by the derivative of the inner function.
- Evaluating the outer derivative at `x` instead of at `u`.

## Key takeaways
Backpropagation is the chain rule applied backwards through the layers.

## Practice
1. Find the derivative of `y = (2x - 5)^3`.
2. Find the derivative of `y = (x^2 + 1)^2` at `x = 2`.
