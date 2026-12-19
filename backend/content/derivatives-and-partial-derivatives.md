## Learning objectives
- Understand a derivative as a slope
- Compute partial derivatives

## Introduction
A derivative tells you how much the output changes when the input changes a little. In training we need the derivative of the loss with respect to every weight.

## Analogy
The speed of a car is the derivative of its position. The speedometer tells you how fast the position is changing right now.

## Real-life example
A taxi meter charges different amounts per minute in heavy traffic and on an empty road. How fast the fare changes with time is its derivative. Partial derivatives handle the case where the fare also depends on distance.

## Math
If `f(x) = x^2` then `f'(x) = 2x`. For two variables take `f(x,y) = x^2 * y`.
A partial derivative changes one variable and treats the others as constants.
`df/dx = 2xy` and `df/dy = x^2`. At `(x=3, y=2)` they are `12` and `9`.

## Code
```python
def f(x, y): return x**2 * y
h = 1e-5
dfdx = (f(3 + h, 2) - f(3, 2)) / h
dfdy = (f(3, 2 + h) - f(3, 2)) / h
print(round(dfdx, 2), round(dfdy, 2))   # 12.0 9.0
```
Line by line: `h` is a very small step. `(f(x+h) - f(x)) / h` estimates the slope. This is called a numerical derivative.

## Common mistakes
- Changing the other variable too when taking a partial derivative.
- Making `h` extremely small (such as 1e-15), which causes floating-point errors.

## Key takeaways
The partial derivatives of the loss with respect to the weights together form the gradient.

## Practice
1. Find the derivative of `f(x) = 3x^2 + 2x`.
2. Write both partial derivatives of `f(x,y) = x*y + y^2`.
