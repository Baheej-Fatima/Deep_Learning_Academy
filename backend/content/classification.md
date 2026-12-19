## Learning objectives
- Understand what classification is
- Understand logistic regression and probabilities

## Introduction
In classification the output is a **category**: spam or not spam, dog or cat, a digit from 0 to 9.

## Analogy
A post office clerk looks at a letter and puts it into the right city's box. That is choosing a category, not producing a number.

## Real-life example
A bank's app decides whether a card payment is 'fraud' or 'normal'. The output is a category, and the predicted probability decides whether the card gets blocked.

## Math
Logistic regression first computes a score `z = w*x + b` and then turns it into a probability with the sigmoid: `p = 1 / (1 + e^(-z))`. If `p > 0.5` the class is 1.

## Code
```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
X, y = load_iris(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
clf = LogisticRegression(max_iter=200).fit(Xtr, ytr)
print(clf.score(Xte, yte))                 # test accuracy
print(clf.predict_proba(Xte[:1]).round(2)) # probability of each class
```
Line by line: first we split into train and test, then fit on the training data. Always measure accuracy on the **test** data.

## Common mistakes
- Measuring accuracy on the training data.
- Trusting accuracy alone when the classes are imbalanced.

## Key takeaways
The last layer of a classification network is usually softmax or sigmoid.

## Practice
1. What should the three values from `predict_proba` add up to?
2. Set `test_size` to 0.5 and look at the accuracy.
