## Learning objectives
- Understand bias and variance
- See how complexity relates to error

## Introduction
A model makes mistakes for two reasons: it is too simple (**bias**), or it memorizes the noise in the data (**variance**).

## Analogy
High bias: a student solves every question with one formula and is wrong everywhere. High variance: a student memorized old papers and gets stuck when a new question appears.

## Real-life example
A student who studies only one chapter (high bias) fails every exam. A student who memorizes last year's paper (high variance) fails as soon as the questions change.

## Math
Expected error ≈ `bias^2 + variance + noise`. As complexity grows, bias goes down and variance goes up. You want the sweet spot in between.

## Code
```python
import numpy as np
rng = np.random.default_rng(0)
x = np.linspace(0, 1, 20); y = np.sin(2 * np.pi * x) + rng.normal(0, 0.2, 20)
xt = np.linspace(0, 1, 200); yt = np.sin(2 * np.pi * xt)
for deg in (1, 3, 9):
    c = np.polyfit(x, y, deg)
    tr = np.mean((np.polyval(c, x) - y) ** 2)
    te = np.mean((np.polyval(c, xt) - yt) ** 2)
    print(deg, round(tr, 3), round(te, 3))
```
Line by line: degree 1 is too simple (both errors are high). Degree 9 fits the training data very well but often does worse on the test data.

## Common mistakes
- Choosing a model by looking at the training error only.
- Thinking the cure for high variance is a more complex model.

## Key takeaways
Look at both errors, training and validation. A big gap means high variance. If both errors are high it means high bias.

## Practice
1. Run the code and say which degree looks best.
2. Increase the number of points from 20 to 200 and look at degree 9 again.
