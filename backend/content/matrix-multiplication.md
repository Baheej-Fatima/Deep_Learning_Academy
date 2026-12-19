## Learning objectives
- Learn the matrix multiplication rule and how shapes combine
- See a neural network layer as a matrix multiplication

## Introduction
Matrix multiplication is the most frequently used operation in deep learning. The output of a layer, `y = xW + b`, is built with it.

## Analogy
Imagine the sales of a shop over 2 days (rows) and the price of each item (columns). Multiplying them gives the total income per day.

## Real-life example
A company has 3 products and 2 shops. A matrix of sales (shops x products) multiplied by a vector of prices gives the total income of each shop in one operation.

## Math
Rule: `(m x n) @ (n x p) = (m x p)`. The two inner numbers `n` must match.
For `[[1,2],[3,4]] @ [[5,6],[7,8]]` the first element is `1*5 + 2*7 = 19`, so the result is `[[19,22],[43,50]]`.

## Code
```python
import numpy as np
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])
print(A @ B)    # [[19 22] [43 50]]
print(A * B)    # elementwise: [[5 12] [21 32]]
x = np.random.rand(1, 3); W = np.random.rand(3, 2)
print((x @ W).shape)   # (1, 2)
```
Line by line: `@` is matrix multiplication while `*` is only elementwise. The last line shows a layer that turns 3 inputs into 2 outputs.

## Common mistakes
- Using `*` when you mean matrix multiplication.
- Shapes that do not match (`(2,3) @ (2,3)` raises an error).

## Key takeaways
A layer is a matrix multiplication plus a bias plus an activation. Remember the rule: the inner numbers match and the outer numbers form the result.

## Practice
1. What is the shape of `(5,3) @ (3,7)`?
2. Compute `[[1,0],[0,1]] @ [[2,3],[4,5]]` by hand. What do you notice?
