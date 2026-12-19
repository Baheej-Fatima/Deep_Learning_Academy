## Learning objectives
- Understand precision, recall and F1
- Understand cross-validation

## Introduction
Accuracy alone is not enough. On data that is 99% non-fraud, a model that always says "non-fraud" gets 99% accuracy but is useless.

## Real-life example
A cancer screening test must catch almost every real case (high recall), even if a few healthy people are called back for a second test. A spam filter prefers high precision so that real mail is never lost.

## Math
TP are correct positives, FP are wrong positives and FN are positives that were missed.
`precision = TP / (TP + FP)`, `recall = TP / (TP + FN)`, `F1 = 2PR / (P + R)`.
With `TP=40, FP=10, FN=20`: precision is 0.8, recall is 0.67 and F1 is 0.73.

## Analogy
Fishing with a net: precision is how many of the things you caught were fish. Recall is how many of all the fish in the lake you caught.

## Code
```python
from sklearn.datasets import load_iris
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
X, y = load_iris(return_X_y=True)
s = cross_val_score(LogisticRegression(max_iter=200), X, y, cv=5)
print(s.round(2), s.mean().round(3))
tp, fp, fn = 40, 10, 20
p, r = tp / (tp + fp), tp / (tp + fn)
print(round(p, 2), round(r, 2), round(2 * p * r / (p + r), 2))   # 0.8 0.67 0.73
```
Line by line: `cv=5` splits the data into 5 parts and uses each part once as the test set, giving 5 scores. Their average is more reliable.

## Common mistakes
- Looking only at accuracy on imbalanced data.
- Letting preprocessing leak across the folds in cross-validation.

## Key takeaways
Choose the metric to fit the problem: recall matters in a medical test and precision matters in a spam filter.

## Practice
1. Find precision, recall and F1 for `TP=30, FP=30, FN=10`.
2. Use `cv=10` and look at how spread out the scores are.
