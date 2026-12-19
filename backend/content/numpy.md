## Learning objectives
- Understand NumPy arrays, shapes and vectorized operations
- Understand the basic idea of broadcasting

## Introduction
NumPy does fast calculations on large arrays of numbers. Deep learning tensors are the bigger sibling of NumPy arrays.

## Analogy
A Python loop counts grains of rice one by one. NumPy lifts the whole sack at once.

## Real-life example
A photo is just a grid of numbers. Making it brighter means adding 30 to every pixel. With NumPy that is one line (`img + 30`) instead of a loop over millions of pixels.

## Math
Elementwise: `[1,2,3] + [10,20,30] = [11,22,33]`. Broadcasting: when you add shape `(3,)` to shape `(2,3)`, the vector is applied to every row.

## Code
```python
import numpy as np
a = np.array([[1, 2, 3], [4, 5, 6]])    # shape (2, 3)
b = np.array([10, 20, 30])              # shape (3,)
print(a + b)             # broadcasting
print(a.mean(axis=0))    # mean of each column -> [2.5 3.5 4.5]
print(a.reshape(3, 2).shape)
```
Line by line: `axis=0` collapses the rows, so you get one value per column. `reshape` changes the shape (the number of elements must stay the same).

## Common mistakes
- Using Python loops when a vectorized operation exists.
- Mixing up what `axis` means.

## Key takeaways
Watch your shapes. Most deep learning bugs are shape mismatches.

## Practice
1. Create `np.arange(12).reshape(3,4)` and find the sum of each row.
2. Normalize an array: `(x - mean) / std`.
