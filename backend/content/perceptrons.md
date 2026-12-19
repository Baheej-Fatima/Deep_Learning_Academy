## Learning objectives
- Understand what a perceptron is and how it works as the simplest neural network unit.  
- Learn the role of weights, bias, and the activation (step) function.  
- See a concrete real‑world problem that can be solved with a perceptron.  
- Follow the basic math that governs a perceptron’s prediction and learning rule.  
- Write and run a tiny perceptron implementation in Python (using NumPy).  
- Recognize common pitfalls when building or training perceptrons.  
- Be able to practice the concept with short exercises.

---

## Introduction
A **perceptron** is the oldest model of an artificial neuron, introduced by Frank Rosenblatt in 1958.  
Think of it as a tiny decision‑making machine: it receives several numbers (features), combines them linearly, adds a constant (bias), and then decides whether the result belongs to class 0 or class 1.  
Because it only outputs two possible values, a perceptron is a **binary classifier**—the building block of more complex neural networks.

---

## Detailed explanation
1. **Inputs** – A vector **x** = \([x_1, x_2, …, x_n]\) that represents the data point.  
2. **Weights** – A vector **w** = \([w_1, w_2, …, w_n]\) that tells the perceptron how important each input is.  
3. **Bias** – A single number **b** that shifts the decision boundary left or right.  
4. **Linear combination** – Compute the sum  
   \[
   z = w_1x_1 + w_2x_2 + … + w_nx_n + b = \mathbf{w}\cdot\mathbf{x} + b
   \]  
5. **Activation (step) function** –  
   \[
   \text{output}= 
   \begin{cases}
   1 & \text{if } z \ge 0 \\
   0 & \text{if } z < 0
   \end{cases}
   \]  
   This turns the continuous value *z* into a hard 0/1 decision.

During training the perceptron adjusts **w** and **b** so that its predictions match the known labels. The classic rule (the perceptron learning rule) updates the parameters proportionally to the error.

---

## Real‑life example
**Spam email filter (very simple version).**  
Each incoming email can be described by two binary features:

| Feature | Meaning |
|---------|---------|
| \(x_1\) | Contains the word “free”? (1 = yes, 0 = no) |
| \(x_2\) | Has an attachment? (1 = yes, 0 = no) |

A perceptron learns weights \(w_1, w_2\) and bias \(b\) that separate “spam” (output = 1) from “not spam” (output = 0). After training, if an email says “free” and has an attachment, the perceptron may output 1 → flagged as spam. This tiny model shows how a linear combination of simple cues can make a binary decision.

---

## Math
- **Linear combination:** \(z = \mathbf{w}\cdot\mathbf{x} + b\)  
  - \(\mathbf{w}\cdot\mathbf{x}\) = sum of each weight multiplied by its corresponding input.  
- **Step activation:**  
  \[
  \hat{y}= \begin{cases}
  1 & \text{if } z \ge 0\\
  0 & \text{otherwise}
  \end{cases}
  \]  
- **Learning rule (for each training example \((\mathbf{x}, y)\))**  
  \[
  \mathbf{w} \leftarrow \mathbf{w} + \eta (y-\hat{y})\mathbf{x}
  \]  
  \[
  b \leftarrow b + \eta (y-\hat{y})
  \]  
  - \(\eta\) is the learning rate (small positive number).  
  - \(y\) is the true label, \(\hat{y}\) is the perceptron’s prediction.  
  - If prediction is correct, \((y-\hat{y}) = 0\) → no change.  
  - If prediction is wrong, weights move in the direction that would have increased the correct output.

---

## Code
```python
import numpy as np

# ---- data ----------------------------------------------------
# X: 4 samples, 2 features each (as in the spam example)
X = np.array([[1, 1],   # free + attachment  -> likely spam
              [1, 0],   # free only
              [0, 1],   # attachment only
              [0, 0]])  # nothing
y = np.array([1, 1, 0, 0])          # true labels (spam=1)

# ---- perceptron parameters ------------------------------------
np.random.seed(0)
w = np.random.randn(2)   # random start weights
b = 0.0                   # bias
eta = 0.1                 # learning rate
epochs = 10

# ---- training loop --------------------------------------------
for epoch in range(epochs):
    for xi, target in zip(X, y):
        z = np.dot(w, xi) + b          # linear combination
        y_pred = 1 if z >= 0 else 0   # step activation
        error = target - y_pred
        # update rule
        w += eta * error * xi
        b += eta * error
    # optional: print progress
    # print(f'Epoch {epoch+1}: w={w}, b={b}')

# ---- test ------------------------------------------------------
test = np.array([1, 0])          # email with "free" but no attachment
z = np.dot(w, test) + b
print('Spam' if z >= 0 else 'Not spam')
```
**Line‑by‑line explanation**

1. `import numpy as np` – brings in NumPy for vector math.  
2. `X` holds four training examples, each with two binary features.  
3. `y` holds the correct class (1 = spam, 0 = not spam).  
4. Randomly initialise weights `w`; bias `b` starts at 0.  
5. `eta` is the learning rate, `epochs` how many passes over the data.  
6. Outer loop iterates over epochs; inner loop processes each sample.  
7. `z = np.dot(w, xi) + b` computes the linear combination.  
8. `y_pred = 1 if z >= 0 else 0` applies the step activation.  
9. `error = target - y_pred` is the difference we need to correct.  
10. `w += eta * error * xi` updates each weight proportionally to the error and the input.  
11. `b += eta * error` updates the bias similarly.  
12. After training, we test a new email (`[1,0]`).  
13. The final `print` tells us whether the perceptron classifies it as spam.

The code runs in any Python environment with NumPy installed.

---

## Common mistakes
| Mistake | Why it hurts | Fix |
|---------|--------------|-----|
| Using a **large learning rate** (e.g., 1.0) | Updates overshoot optimal weights, causing oscillation or divergence. | Start with a small \(\eta\) (0.01–0.1) and adjust if learning is too slow. |
| Forgetting the **bias term** | Decision boundary is forced through the origin, limiting flexibility. | Always include `b` and update it with the same rule as weights. |
| Applying the perceptron to **non‑linearly separable data** | The model cannot find a perfect boundary, leading to perpetual errors. | Use more complex models (multi‑layer networks) or transform features. |
| Not shuffling data each epoch | Model may learn patterns of the data order rather than the underlying relationship. | Randomly permute `X` and `y` at the start of each epoch. |

---

## Key takeaways
- A perceptron is a single linear neuron that outputs 0 or 1 via a step function.  
- It learns by adjusting weights and bias in proportion to the prediction error.  
- The model can only solve problems that are **linearly separable**.  
- The perceptron learning rule is simple, making it an excellent teaching tool for neural‑network fundamentals.  

---

## Practice
1. **Manual update:**  
   Given a perceptron with \(w = [0.5, -0.3]\), \(b = 0.1\), learning rate \(\eta = 0.2\), and a training example \(x = [1, 1]\) with true label \(y = 1\), compute the updated \(w\) and \(b\) after one step.

2. **Implement a bias‑free perceptron:**  
   Modify the code above to **remove** the bias term (set `b = 0` and never update it). Run the same training data and observe the final predictions. Explain what changed.

3. **Explore separability:**  
   Create a tiny dataset of three points in 2‑D that **cannot** be separated by a straight line (e.g., XOR pattern). Try training a perceptron on it and report the final error. What does this tell you about the perceptron’s limits?