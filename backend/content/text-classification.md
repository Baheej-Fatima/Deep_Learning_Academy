## Learning objectives
- Understand what **text classification** is and where it is used.  
- Learn the basic pipeline: preprocessing → vectorisation → model → evaluation.  
- Grasp the simple mathematics behind bag‑of‑words and logistic regression.  
- Write a tiny end‑to‑end classifier in Python with scikit‑learn.  
- Recognise common pitfalls and how to avoid them.  

---

## Introduction
Text classification means assigning a label (or several labels) to a piece of text.  
Examples: spam vs. ham email, sentiment (positive/negative) of a review, topic of a news article.  
Even though the input is words, we can treat it like any other numeric data once we convert the words into numbers.

---

## Detailed explanation
1. **Collect data** – a list of texts and their corresponding labels.  
2. **Clean & tokenise** – lower‑casing, removing punctuation, splitting into words (tokens).  
3. **Vectorise** – turn each document into a fixed‑length numeric vector. The simplest method is **Bag‑of‑Words (BoW)**: count how many times each word from a vocabulary appears.  
4. **Choose a model** – for beginners, **logistic regression** works well; it learns a weight for each word.  
5. **Train** – adjust the weights to minimise a loss (cross‑entropy).  
6. **Evaluate** – compute accuracy, precision, recall on a held‑out test set.  

The pipeline can be visualised as:

```
raw text → clean/tokenise → BoW vector → logistic regression → label
```

---

## Real‑life example
Imagine a **customer‑support chatbot** for an online retailer.  
When a user writes a message, the system must decide quickly whether the query is about:

- **Order status**
- **Returns & refunds**
- **Technical issue**
- **General question**

By training a text classifier on past chat logs, the bot can route the message to the right department automatically, reducing response time and improving customer satisfaction.

---

## Math
For a document represented by a BoW vector $\mathbf{x} \in \mathbb{R}^V$ (where $V$ is vocabulary size) and a binary label $y \in \{0,1\}$, logistic regression predicts:

$$
\hat{y} = \sigma(\mathbf{w}^\top \mathbf{x} + b)
$$

- $\mathbf{w}$: weight vector (one weight per word).  
- $b$: bias term.  
- $\sigma(z) = \frac{1}{1+e^{-z}}$: sigmoid function, squashes any real number to $(0,1)$.  

The loss for one example is the **binary cross‑entropy**:

$$
\mathcal{L}(y,\hat{y}) = -\big[ y\log(\hat{y}) + (1-y)\log(1-\hat{y}) \big]
$$

Training adjusts $\mathbf{w}$ and $b$ to minimise the average loss over all training examples.

---

## Code
```python
# 1️⃣ Imports
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer   # BoW
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 2️⃣ Sample data
texts = [
    "I want to know where my order is",          # order status
    "How do I return a product?",               # returns
    "My phone screen is cracked",               # technical
    "What are your opening hours?"              # general
]
labels = [0, 1, 2, 3]          # 0‑order, 1‑returns, 2‑technical, 3‑general

# 3️⃣ Train‑test split
X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.25, random_state=42
)

# 4️⃣ Vectorise (Bag‑of‑Words)
vectorizer = CountVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)   # learn vocab on train set
X_test_vec  = vectorizer.transform(X_test)        # same vocab for test

# 5️⃣ Model
clf = LogisticRegression(multi_class='multinomial', solver='lbfgs', max_iter=200)
clf.fit(X_train_vec, y_train)                    # learn weights

# 6️⃣ Predict & evaluate
y_pred = clf.predict(X_test_vec)
print("Accuracy:", accuracy_score(y_test, y_pred))
```
**Line‑by‑line explanation**

1. Import needed libraries. `CountVectorizer` builds the BoW matrix; `LogisticRegression` is the classifier.  
2. Define a tiny dataset of four sentences and integer labels.  
3. Split data so we can test on unseen examples.  
4. Convert texts to numeric vectors; `fit_transform` learns the vocabulary from the training set, `transform` applies it to the test set.  
5. Initialise a multinomial logistic regression (handles >2 classes) and train it with `.fit`.  
6. Predict on the test set and print the accuracy.

The code runs in a few seconds on any modern Python environment.

---

## Common mistakes
| Mistake | Why it hurts | Fix |
|---------|--------------|-----|
| Using the **same vocabulary** for train and test (i.e., fitting the vectoriser on the whole dataset). | Leaks information from test to model → overly optimistic scores. | Fit `CountVectorizer` **only** on training data. |
| Forgetting to **lower‑case** or remove punctuation. | Same word appears as “Order” and “order”, splitting the count. | Apply `text.lower()` and simple regex cleaning before vectorisation. |
| Choosing a **tiny vocabulary** (e.g., max_features=5) for a real problem. | Model cannot see important words → poor performance. | Start with a reasonable size (e.g., top 2,000 words) or use TF‑IDF weighting. |
| Ignoring **class imbalance** (e.g., 90 % of messages are “order status”). | Accuracy looks high while minority classes are never predicted. | Use `class_weight='balanced'` in `LogisticRegression` or resample the data. |

---

## Key takeaways
- Text classification = map text → label; the core steps are cleaning, vectorising, modelling, evaluating.  
- Bag‑of‑Words + logistic regression is a solid baseline that is easy to understand and implement.  
- The math is just a weighted sum of word counts passed through a sigmoid (or softmax for multiple classes).  
- Always keep the preprocessing pipeline consistent between training and inference.  

---

## Practice
1. **Add a new class** “billing question” with two example sentences, retrain the model, and report the new accuracy.  
2. Replace `CountVectorizer` with `TfidfVectorizer` and observe how the predictions change. Explain why TF‑IDF can help.  
3. Implement a simple **stop‑word removal** step (e.g., remove “the”, “is”, “and”) before vectorisation and compare the result to the baseline.