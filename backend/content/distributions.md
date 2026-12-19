## Learning objectives
- Know the normal, uniform and Bernoulli distributions
- Remember the 68-95-99.7 rule

## Introduction
A distribution tells you which values occur, and how often. Random weight initialization and data analysis both rely on it.

## Analogy
Think of people's heights: most are average, and very short or very tall people are rare. This bell shape is the normal distribution.

## Real-life example
Heights of adults in a city follow a bell curve: most people are near the average. Clothing brands use this to decide how many pieces of each size to make.

## Math
For a normal distribution `N(mean, std)`, about 68% of the data lies within `±1 std` of the mean, 95% within `±2 std` and 99.7% within `±3 std`.
Uniform: every value is equally likely. Bernoulli: two outcomes (0 or 1), like a coin.

## Code
```python
import numpy as np
rng = np.random.default_rng(0)
w = rng.normal(0, 1, 100000)
print(w.mean().round(2), w.std().round(2))     # about 0 and 1
print((np.abs(w) < 1).mean().round(2))          # about 0.68
coin = rng.integers(0, 2, 10)                   # 10 samples of a fair coin
print(coin)
```
Line by line: `normal(0,1,n)` draws n random numbers, and `abs(w) < 1` counts the values within 1 std of the mean.

## Common mistakes
- Assuming all data is normally distributed.
- Initializing all weights to zero (all neurons would learn the same thing).

## Key takeaways
Weights start as small random normal values, and a histogram is the easiest way to see a distribution.

## Practice
1. Draw a histogram of `rng.uniform(0, 1, 1000)`.
2. Check with code what percent of normal data lies within `±2 std`.
