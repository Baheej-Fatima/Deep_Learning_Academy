## Learning objectives
- Understand mean, variance and standard deviation
- Describe data with a few numbers

## Introduction
Statistics describes data with a few small numbers. Techniques such as normalization are built on them.

## Analogy
Two classes can both have an average mark of 60. In one class everyone scores 55 to 65, in the other the marks range from 20 to 100. The standard deviation shows this difference.

## Real-life example
A cricket coach compares two batsmen who both average 40. One scores 35 to 45 every time, the other scores either 0 or 100. The standard deviation shows who is reliable.

## Math
`mean = sum(x) / n`, `variance = sum((x - mean)^2) / n`, `std = sqrt(variance)`.
For the data `[2,4,4,4,5,5,7,9]` the mean is `5`, the variance is `32/8 = 4` and the std is `2`.

## Code
```python
import numpy as np
x = np.array([2, 4, 4, 4, 5, 5, 7, 9])
print(x.mean(), x.var(), x.std())   # 5.0 4.0 2.0
z = (x - x.mean()) / x.std()        # standardization
print(z.mean().round(6), z.std())   # about 0 and 1
```
Line by line: `var` and `std` use the population formula by default. For a sample use `ddof=1`. Standardization gives mean 0 and std 1.

## Common mistakes
- Looking only at the mean and ignoring the spread.
- Not checking for outliers.

## Key takeaways
Standardizing features often makes training faster and more stable.

## Practice
1. Compute the mean and std of `[1,2,3,4,5]` by hand.
2. Add an outlier (such as 100) and see how the mean and std change.
