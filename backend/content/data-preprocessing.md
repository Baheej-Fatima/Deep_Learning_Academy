## Learning objectives
- Handle missing values, scale features and split data into train and test sets

## Introduction
A model cannot learn well from messy data. Preprocessing makes features share a similar scale and keeps test data from leaking into training.

## Analogy
In a school exam, the syllabus and the question paper are kept separate. If you see the paper first, your result is fake.

## Real-life example
A hospital builds a model on last year's patients and tests it on this year's. If it also normalizes using this year's patients, the model has 'peeked'. In real use it can never peek at tomorrow's patients.

## Math
Standardization: `z = (x - mean) / std`. The mean and std come from the **training data only**.

## Code
```python
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
X = np.random.rand(100, 3) * 100
y = np.random.randint(0, 2, 100)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
sc = StandardScaler().fit(Xtr)     # fit on training data only
Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
print(Xtr.mean(axis=0).round(2))   # about 0
```
Line by line: split first, then fit the scaler on the training data, then transform both sets.

## Common mistakes
- Fitting the scaler on the whole dataset (data leakage).
- Not setting `random_state` (results cannot be reproduced).

## Key takeaways
Split first, then preprocess. Keep the test data "hungry" and untouched.

## Practice
1. Change `random_state` and watch how the mean changes.
2. Fill missing values using `SimpleImputer`.
