## Learning objectives
- Understand what regression is, including linear regression
- Explain slope and intercept

## Introduction
In regression we predict a **continuous number**, such as the price of a house or tomorrow's temperature.

## Analogy
Estimating a shop bill: every item has a price (the slope) and there is one fixed packing charge (the intercept).

## Real-life example
A real estate website predicts the price of a house from its area, location and age. The answer is a number such as Rs 12.5 million, not a category.

## Math
`y = w * x + b`. `w` is the slope (how much y grows when x grows) and `b` is the intercept (y when `x = 0`).
If `y = 2x + 1` then at `x = 10` we get `y = 21`.

## Code
```python
import numpy as np
from sklearn.linear_model import LinearRegression
X = np.array([[1], [2], [3], [4]]); y = np.array([3, 5, 7, 9])
m = LinearRegression().fit(X, y)
print(m.coef_[0].round(2), m.intercept_.round(2))   # 2.0 1.0
print(m.predict([[10]]).round(1))                    # [21.]
```
Line by line: `fit` finds the best line, `coef_` is the slope, `intercept_` is b, and `predict` gives y for new x values.

## Common mistakes
- Passing X as a 1-D array (sklearn expects 2-D `(n, features)`).
- Using regression where classification is needed.

## Key takeaways
A single neuron is really linear regression (without the activation).

## Practice
1. What are the slope and intercept for the data `[(1,2),(2,4),(3,6)]`?
2. Add one more feature to `X` and fit again.
