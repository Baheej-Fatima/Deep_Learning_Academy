## Learning objectives
- Create a DataFrame, filter rows and group data
- Find missing values

## Introduction
Pandas handles table-like data (CSV, Excel). It is the tool you use to understand and clean data before giving it to a model.

## Analogy
A DataFrame is a smart Excel sheet that you control with code.

## Real-life example
A bank keeps its customers in a table (age, income, defaulted). Before predicting loan defaults, an analyst uses pandas to find missing incomes and to compare the default rate of each age group.

## Code
```python
import pandas as pd
df = pd.DataFrame({"age": [20, 25, None, 40], "city": ["A", "B", "A", "B"], "buy": [0, 1, 0, 1]})
print(df.isna().sum())                   # missing values per column
print(df[df["age"] > 21])                # filter rows
print(df.groupby("city")["buy"].mean())  # average per city
```
Line by line: `isna().sum()` counts missing values. `df[condition]` keeps only the rows where the condition is true. `groupby` makes groups and then calculates a value for each group.

## Common mistakes
- Changing the original DataFrame by accident (use `df.copy()`).
- Ignoring missing values.

## Key takeaways
Before modeling, always look at the data with `head()`, `describe()` and `isna()`.

## Practice
1. Run `df["age"].fillna(df["age"].mean())` and explain the result.
2. Find the city with the highest `buy` average.
