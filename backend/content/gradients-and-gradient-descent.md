## Learning objectives
- Understand what a gradient means
- Write and run the gradient descent update rule

## Introduction
The model's mistake is called the **loss**. We want the loss to get smaller. The **gradient** tells us in which direction, and how fast, the loss changes when a weight increases.

## Analogy
You stand on a hill in thick fog and want to reach the valley. You feel the slope under your feet and take a small step downhill. The slope is the gradient and the size of the step is the learning rate.

## Real-life example
A delivery rider in an unfamiliar city can only tell whether the next street takes him closer to the destination. Taking small steps in the better direction again and again is exactly gradient descent.

## Math
Update rule: `w = w - lr * dL/dw`
Example: `L(w) = (w - 3)^2`, so `dL/dw = 2(w - 3)`. With `w = 0` and `lr = 0.1` the gradient is `-6`, so the new `w = 0 + 0.6 = 0.6`.

## Code
```python
w, lr = 0.0, 0.1
for step in range(25):
    grad = 2 * (w - 3)
    w = w - lr * grad
print(round(w, 3))  # close to 3
```
Line by line: `grad` is the slope, we move `w` against the slope, and we repeat 25 times.

## Common mistakes
- A learning rate that is too large makes `w` bounce around and diverge.
- Using plus instead of minus (the loss starts to grow).

## Key takeaways
Training means repeating gradient descent over millions of weights. Backpropagation is just an efficient way to compute those gradients.

## Practice
1. Run the code with `lr=1.1`. What happens?
2. Find the minimum of `L(w) = w^2 + 4w` by hand and with code.
