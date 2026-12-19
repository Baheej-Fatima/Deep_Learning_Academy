## Learning objectives
- Use variables, data types, conditions and loops correctly
- Write small Python programs

## Introduction
Almost every deep learning tool is written in Python. This lesson covers the basics that appear in nearly every ML script.

## Analogy
A variable is a labeled box. You can change what is inside, but the label stays the same.

## Real-life example
When you train a model for 10 epochs, your script literally loops 10 times. A movie app does the same kind of loop: for every user, check each movie and keep the best matches.

## Code
```python
epochs = 3                 # int
lr = 0.01                  # float
name = "mnist"             # str
for e in range(epochs):    # 0, 1, 2
    if e % 2 == 0:
        print(f"epoch {e}: even, lr={lr}")
    else:
        print(f"epoch {e}: odd")
```
Line by line: `range(3)` gives 0, 1, 2. `%` returns the remainder. `f"..."` inserts variables into a string. Indentation (spaces) is part of Python's syntax.

## Common mistakes
- Wrong indentation.
- Mixing up `=` (assign) and `==` (compare).

## Key takeaways
Loops are the backbone of training: a training loop is just a `for` loop over epochs.

## Practice
1. Print the squares of 1 to 10.
2. Add up the list `[3, 8, 1]` using a loop.
