## Learning objectives
- Recognize overfitting and underfitting
- Know how to fix them

## Introduction
**Overfitting:** the model memorizes the training data and does badly on new data. **Underfitting:** the model is so simple that it cannot even learn the training data.

## Analogy
Overfitting: memorizing the answers without understanding the concept. Underfitting: not having studied the syllabus at all.

## Real-life example
A self-driving model trained only on sunny roads of one city drives perfectly there but fails in rain. It memorized one environment instead of learning to drive.

## Code
```python
from sklearn.datasets import make_moons
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
X, y = make_moons(300, noise=0.35, random_state=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, random_state=0)
for d in (1, 4, None):
    t = DecisionTreeClassifier(max_depth=d, random_state=0).fit(Xtr, ytr)
    print(d, round(t.score(Xtr, ytr), 2), round(t.score(Xte, yte), 2))
```
Line by line: `max_depth=None` lets the tree grow as deep as it likes. Its train score is 1.0 but the test score is lower (overfitting). `max_depth=1` is low on both (underfitting).

## The fixes
- Overfitting: more data, regularization, dropout, early stopping, a simpler model.
- Underfitting: a bigger model, more features, more training.

## Common mistakes
- Changing the model again and again to improve the test score (the test set "leaks"; use a validation set instead).

## Key takeaways
The gap between the training and validation curves reveals overfitting.

## Practice
1. Try `max_depth=2, 3, 5, 8` and pick the best.
2. Does more data shrink the gap? Test it.
