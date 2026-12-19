## Learning objectives
- Turn categorical features into numbers
- Create new useful features

## Introduction
A model only understands numbers. Building good inputs is called feature engineering, and it often helps more than changing the model.

## Analogy
Washing and cutting vegetables before you cook: the preparation that comes before the real cooking.

## Real-life example
To predict taxi fares, the raw pickup time is less useful than features such as 'is it rush hour' or 'is it the weekend'. Creating such features often helps more than changing the model.

## Code
```python
import pandas as pd
df = pd.DataFrame({"city": ["A", "B", "A"], "area": [100, 250, 120], "rooms": [2, 5, 3]})
df = pd.get_dummies(df, columns=["city"], dtype=int)    # one-hot encoding
df["area_per_room"] = df["area"] / df["rooms"]          # a new feature
print(df)
```
Line by line: `get_dummies` creates a 0/1 column for each city. `area_per_room` is a new, more meaningful feature built from two columns.

## Common techniques
- One-hot encoding (categories), scaling or standardization (numbers).
- Taking the day or month from a date, making ratios, filling missing values.

## Common mistakes
- Writing categories as 1, 2, 3 (the model will think 3 > 1, but there is no order).
- Building features from information in the test data.

## Key takeaways
Deep learning learns features by itself, but feature engineering is still very useful for small tabular data.

## Practice
1. Think of one more feature that would help predict price.
2. Scale `area` and `rooms` with `StandardScaler`.
