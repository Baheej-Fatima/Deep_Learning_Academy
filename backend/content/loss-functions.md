## Learning objectives
- Know MSE, MAE and cross-entropy
- Choose the right loss

## Introduction
The loss is a single number that tells you how wrong the model is. The goal of training is to make it smaller.

## Analogy
In an exam, marks are deducted for mistakes: more for big mistakes, less for small ones. The loss function decides how mistakes are punished.

## Real-life example
A delivery app predicts 30 minutes but the food arrives after 50. A loss function turns that 20-minute miss into one number, so the model knows how bad it was and how to adjust.

## Math
- MSE: `mean((y - p)^2)`. Big mistakes are punished more (squaring).
- MAE: `mean(|y - p|)`.
- Binary cross-entropy: `-[y*log(p) + (1-y)*log(1-p)]`. If `y = 1` and `p = 0.9` the loss is `0.105`. If `p = 0.1` it is `2.303`, which is much larger.

## Code
```python
import numpy as np
print(round(-np.log(0.9), 3))     # 0.105
print(round(-np.log(0.1), 3))     # 2.303
a = np.array([1., 2., 3.]); b = np.array([2., 2., 5.])
print(np.mean((a - b) ** 2), np.mean(np.abs(a - b)))   # 1.666... 1.0
```
Line by line: the first two lines show cross-entropy for one sample, and the last line gives MSE and MAE.

## Common mistakes
- Using MSE for classification (cross-entropy is better).
- Forgetting that `log(0)` is undefined.

## Key takeaways
Regression uses MSE or MAE. Classification uses cross-entropy. The loss must be differentiable so that gradient descent can work.

## Practice
1. Compute the binary cross-entropy for `y=0, p=0.2`.
2. Add an outlier and compare how MSE and MAE react.
