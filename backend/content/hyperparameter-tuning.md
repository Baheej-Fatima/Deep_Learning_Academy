## Learning objectives
- Understand what hyperparameters are and how they differ from model parameters.  
- Learn why tuning hyperparameters matters for model performance.  
- Get familiar with common hyperparameter‑tuning strategies (grid search, random search, Bayesian).  
- Be able to apply a simple tuning workflow using scikit‑learn.  
- Recognize typical pitfalls and how to avoid them.

## Introduction
When you train a neural network, the training algorithm adjusts **parameters** (weights and biases) to fit the data. **Hyperparameters** are settings you choose *before* training begins: learning rate, number of layers, batch size, dropout rate, etc. They control how the learning process behaves. Picking good hyperparameters can be the difference between a model that barely learns and one that achieves state‑of‑the‑art accuracy.

## Detailed explanation
1. **Identify the hyperparameters** – List the knobs you can turn for your model. For a simple feed‑forward network these might be:
   - `learning_rate`
   - `num_hidden_units`
   - `batch_size`
   - `dropout_rate`
2. **Define a search space** – For each knob decide a range or a set of possible values. Example: `learning_rate ∈ {0.001, 0.01, 0.1}`.
3. **Choose a search strategy** –  
   - **Grid Search**: try every combination (exhaustive but costly).  
   - **Random Search**: sample random combinations (often finds good settings faster).  
   - **Bayesian Optimization**: builds a probabilistic model of performance and selects promising points (more advanced).
4. **Evaluation metric** – Decide what you will measure (accuracy, F1, validation loss). Use a **validation set** that the model never sees during training.
5. **Cross‑validation (optional)** – Split the validation data into folds to reduce variance of the metric.
6. **Run the search** – Train a model for each hyperparameter setting, record the metric, and keep the best configuration.
7. **Retrain** – Once the best hyperparameters are found, train a final model on the full training set (including the previous validation data) and evaluate on a held‑out test set.

## Real‑life example
Imagine you are a coffee shop owner who wants to brew the perfect espresso. The **beans**, **water temperature**, **grind size**, and **pressure** are like hyperparameters. You can’t change the coffee beans (the data) while brewing, but you can adjust the other settings. By trying a few combinations (grid or random search) and tasting the result (validation metric), you discover the recipe that yields the best flavor. Once you have the optimal settings, you brew a large batch for customers (final training on all data). This analogy shows why systematic tuning matters: the right “pressure” and “temperature” can dramatically improve the outcome.

## Math
The goal of hyperparameter tuning is to solve a **nested optimization** problem:

\[
\theta^{*}, \lambda^{*} = \underset{\lambda}{\arg\min}\; \underbrace{\Big( \underset{\theta}{\min}\; \mathcal{L}_{\text{train}}(\theta; \lambda) \Big)}_{\text{train model with hyperparameters }\lambda}
\]

- \(\theta\) – model parameters (weights).  
- \(\lambda\) – hyperparameters (learning rate, etc.).  
- \(\mathcal{L}_{\text{train}}\) – training loss (e.g., cross‑entropy).  

We cannot compute the inner minimum analytically, so we approximate it by actually training the model for each \(\lambda\) and measuring performance on a validation set.

## Code
Below is a minimal example using **scikit‑learn** to tune a `RandomForestClassifier` (the idea transfers to deep nets).

```python
# 1️⃣ Import libraries
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier

# 2️⃣ Load data and split
X, y = load_iris(return_X_y=True)               # features X, labels y
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42)       # 80% train, 20% validation

# 3️⃣ Define model and hyperparameter grid
model = RandomForestClassifier(random_state=42)
param_grid = {
    'n_estimators': [50, 100],      # number of trees
    'max_depth': [3, 5, None],      # depth of each tree
    'min_samples_split': [2, 5]     # minimum samples to split a node
}

# 4️⃣ Set up GridSearchCV (performs exhaustive search)
grid = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    scoring='accuracy',            # metric to maximize
    cv=3,                          # 3‑fold cross‑validation on training data
    n_jobs=-1)                     # use all CPUs

# 5️⃣ Run the search
grid.fit(X_train, y_train)

# 6️⃣ Inspect best hyperparameters and validation score
print("Best hyperparameters:", grid.best_params_)
print("Best cross‑validated accuracy:", grid.best_score_)

# 7️⃣ Evaluate on the held‑out validation set
val_score = grid.best_estimator_.score(X_val, y_val)
print("Validation accuracy:", val_score)
```

**Line‑by‑line explanation**

1. Import needed modules.  
2. Load the Iris dataset and split it into training and validation sets.  
3. Create a `RandomForestClassifier` and a dictionary (`param_grid`) that lists the hyperparameter values we want to try.  
4. `GridSearchCV` builds a grid of all combinations, trains a model for each, and evaluates using 3‑fold cross‑validation.  
5. `fit` runs the whole search.  
6. `best_params_` gives the hyperparameter set with highest cross‑validated accuracy; `best_score_` is that accuracy.  
7. Finally we test the best model on the untouched validation set.

## Common mistakes
| Mistake | Why it hurts | Fix |
|--------|--------------|-----|
| Using the **test set** for tuning | Leads to optimistic performance estimates (data leakage). | Keep a separate test set that is never touched during hyperparameter search. |
| Searching a **tiny range** (e.g., only one learning rate) | May miss the optimal region. | Start with a broad range (log‑scale for learning rates) and narrow down. |
| Ignoring **training time** | Some hyperparameters (e.g., huge batch size) make training impractically slow. | Include computational budget as a constraint; consider random search for efficiency. |
| Not fixing **random seeds** | Results become non‑reproducible. | Set `random_state` for models and data splits. |
| Over‑fitting to the **validation set** by many rounds of tuning | Validation performance inflates. | Use nested cross‑validation or hold‑out a final test set. |

## Key takeaways
- Hyperparameters control *how* a model learns; they are not learned from data.  
- Systematic tuning (grid, random, Bayesian) is essential for strong performance.  
- Always separate training, validation, and test data to obtain unbiased estimates.  
- Start with a wide search space, then refine; random search is often more efficient than exhaustive grid search.  
- Keep track of experiments (values, scores, seeds) for reproducibility.

## Practice
1. **Simple grid search** – Using the code above, add `criterion: ['gini', 'entropy']` to the `param_grid` and observe how the best accuracy changes.  
2. **Random search** – Replace `GridSearchCV` with `RandomizedSearchCV`, set `n_iter=5`, and compare the time taken versus the grid search.  
3. **Neural network tuning** – Build a tiny Keras model for MNIST (one hidden dense layer). Tune `learning_rate` (0.001, 0.01) and `batch_size` (32, 128) using `RandomizedSearchCV` with `KerasClassifier`. Report the best validation accuracy.