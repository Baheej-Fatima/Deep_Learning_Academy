## Learning objectives
- Understand what vectors and matrices are
- Create them in Python with NumPy

## Introduction
A **vector** is a list of numbers, for example the features of a house: `[area, bedrooms, age]`. A **matrix** is a table of vectors: each row is one house.

## Analogy
Think of a spreadsheet. One row is a vector (one house). The whole sheet is a matrix (all houses). The inputs and weights of a neural network have exactly this form.

## Real-life example
A music app describes every song as a vector such as [tempo, energy, loudness]. All songs together form a matrix, and finding similar songs means comparing rows of that matrix.

## Math
Take a vector `x = [2, 3]`. A matrix `A` has a shape `(rows, cols)`. `A[i][j]` is the value in row i and column j. The transpose `A^T` swaps rows and columns.

## Code
```python
import numpy as np
x = np.array([2, 3])            # vector, shape (2,)
A = np.array([[1, 2], [3, 4]])  # matrix, shape (2, 2)
print(x.shape, A.shape, A.T)
```
Line by line: the first line imports NumPy, `np.array` turns a list into an array, `.shape` gives the size and `.T` gives the transpose.

## Common mistakes
- Treating shape `(2,)` and shape `(2,1)` as the same thing.
- Mixing up the order of rows and columns.

## Key takeaways
In deep learning both the data and the weights are vectors or matrices, so understanding shapes is the most important skill.

## Practice
1. What is the shape of `np.zeros((3,4))`?
2. Write the transpose of `[[1,2],[3,4]]` by hand.
