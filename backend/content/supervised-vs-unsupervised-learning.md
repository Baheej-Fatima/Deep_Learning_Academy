## Learning objectives
- Understand the difference between supervised and unsupervised learning
- See an example of each in code

## Introduction
If the data comes with **labels** (the correct answers), it is supervised learning. If there are no labels and the model finds patterns by itself, it is unsupervised learning.

## Analogy
Supervised: a teacher gives the correct answer with every question. Unsupervised: you get a pile of photos and are told "put similar ones together".

## Real-life example
Hospitals train models on X-rays that doctors labeled 'pneumonia' or 'healthy' (supervised). A supermarket that groups shoppers by buying habits, with no labels at all, is doing unsupervised learning.

## Code
```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
X = np.array([[1], [2], [3], [10], [11], [12]])
y = np.array([0, 0, 0, 1, 1, 1])
clf = LogisticRegression().fit(X, y)     # supervised: labels (y) are given
print(clf.predict([[2.5], [10.5]]))      # [0 1]
km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(X)   # unsupervised: no y
print(sorted(set(km.labels_)))           # [0, 1]
```
Line by line: `fit(X, y)` learns with labels, while `fit(X)` forms groups from the inputs alone.

## Common mistakes
- Thinking clustering is classification (clusters do not come with names).
- Trying to measure accuracy without labels.

## Key takeaways
Supervised learning covers classification and regression. Unsupervised learning covers clustering and dimensionality reduction. Deep learning is used for both.

## Practice
1. Is spam detection supervised or unsupervised? Why?
2. What kind of task is splitting customers into groups?
