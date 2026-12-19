## Learning objectives
- Understand why experiment tracking is essential in machine‑learning projects.  
- Identify the key components of a good tracking system (parameters, metrics, artifacts, versioning).  
- Learn how to use a popular open‑source tool (MLflow) to log experiments.  
- Be able to read logged results and compare runs to make data‑driven decisions.  

## Introduction
When you train a neural network you usually try many configurations: different learning rates, model depths, data augmentations, etc. Without a systematic way to record **what** you tried **and** **how** it performed, you quickly lose track of the best model and cannot reproduce results. Experiment tracking solves this problem by automatically saving every run’s settings, outcomes, and files in a searchable database.

## Detailed explanation
An experiment run can be broken into four parts:

| Part | What it stores | Why it matters |
|------|----------------|----------------|
| **Parameters** | Hyper‑parameters (e.g., learning rate = 0.001) and environment info (Python version). | Allows you to recreate the exact training conditions. |
| **Metrics** | Numbers that evaluate performance (accuracy, loss, F1‑score) recorded per epoch or step. | Lets you compare runs quantitatively. |
| **Artifacts** | Files produced by the run (model checkpoints, plots, CSV logs). | Enables later inspection or deployment. |
| **Versioning** | Unique run ID and optional Git commit hash. | Guarantees reproducibility and traceability. |

A tracking system provides an API (e.g., `mlflow.log_param`, `mlflow.log_metric`) that you call inside your training script. The system writes these records to a **backend store** (local folder, SQLite, or a remote server) and a **artifact store** (local disk or cloud bucket). Later you can query the store with a UI or programmatically to find the run with the highest validation accuracy, for example.

## Real‑life example
Imagine a data‑science team at an e‑commerce company building a recommendation model. Every week they run dozens of experiments: trying new embedding sizes, adding seasonal features, or switching from Adam to SGD optimizer. By logging each experiment with MLflow, the team can:

1. Quickly see which hyper‑parameter combination gave the best click‑through‑rate (CTR).  
2. Roll back to the exact code version that produced the winning model, ensuring the production deployment matches the tested version.  
3. Share results with product managers through a web UI, turning raw numbers into actionable decisions.

Without tracking, the team would rely on manual notes or scattered log files, leading to duplicated work and hard‑to‑reproduce models.

## Math
For most tracking tasks you only need to record scalar metrics. A common metric is **accuracy**:

$$
\text{Accuracy} = \frac{\text{Number of correct predictions}}{\text{Total number of predictions}}
$$

where:
- *Number of correct predictions* = count of instances where the model’s predicted label equals the true label.  
- *Total number of predictions* = total instances evaluated.

Another example is **cross‑entropy loss** for classification:

$$
\mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N}\sum_{c=1}^{C} y_{i,c}\,\log(p_{i,c})
$$

- $N$: number of samples.  
- $C$: number of classes.  
- $y_{i,c}$: binary indicator (1 if sample $i$ belongs to class $c$, else 0).  
- $p_{i,c}$: predicted probability for class $c$.

These formulas are logged each epoch so you can plot loss curves and spot over‑fitting.

## Code
Below is a minimal, runnable example using **MLflow** with PyTorch. It trains a tiny classifier on the Iris dataset and logs parameters, metrics, and the model file.

```python
import mlflow               # 1️⃣ Import MLflow
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np

# 2️⃣ Prepare data ---------------------------------------------------------
iris = load_iris()
X = StandardScaler().fit_transform(iris.data)   # normalize features
y = iris.target
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
X_val = torch.tensor(X_val, dtype=torch.float32)
y_val = torch.tensor(y_val, dtype=torch.long)

# 3️⃣ Simple model ---------------------------------------------------------
class Net(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.fc1 = nn.Linear(4, hidden)
        self.fc2 = nn.Linear(hidden, 3)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))

model = Net(hidden=10)                     # hyper‑parameter we will log
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)   # another hyper‑parameter

# 4️⃣ Start an MLflow run --------------------------------------------------
with mlflow.start_run() as run:
    # Log hyper‑parameters
    mlflow.log_param("hidden_units", 10)
    mlflow.log_param("learning_rate", 0.01)

    # Training loop
    for epoch in range(30):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train)
        loss = criterion(outputs, y_train)
        loss.backward()
        optimizer.step()

        # Validation accuracy
        model.eval()
        with torch.no_grad():
            preds = torch.argmax(model(X_val), dim=1)
            acc = (preds == y_val).float().mean().item()

        # Log metrics per epoch
        mlflow.log_metric("val_accuracy", acc, step=epoch)
        mlflow.log_metric("train_loss", loss.item(), step=epoch)

    # 5️⃣ Save the trained model as an artifact
    torch.save(model.state_dict(), "iris_model.pt")
    mlflow.log_artifact("iris_model.pt")
```

**Line‑by‑line notes**

1. Import MLflow and required libraries.  
2. Load and normalize the Iris data, then split into train/validation sets.  
3. Define a tiny feed‑forward network; `hidden` is a hyper‑parameter we will track.  
4. Open an MLflow run (`mlflow.start_run`). Inside the block we log parameters, metrics each epoch, and finally the model file as an artifact.  

Run the script once; then start the UI with `mlflow ui` to explore the logged run.

## Common mistakes
| Mistake | Why it hurts | Fix |
|---------|--------------|-----|
| Forgetting to start a run (`mlflow.start_run`). | No data is recorded. | Wrap logging calls inside a `with mlflow.start_run():` block. |
| Overwriting the same artifact name each run. | Later runs hide earlier models. | Include the run ID or timestamp in the filename. |
| Logging raw tensors instead of scalars for metrics. | UI cannot plot them correctly. | Use `mlflow.log_metric(name, value, step)`. |
| Not version‑controlling code (no Git hash). | Reproducing results becomes impossible. | Add `mlflow.log_param("git_commit", <hash>)` or enable MLflow’s automatic source logging. |

## Key takeaways
- Experiment tracking records **what** you did and **how** it performed, enabling reproducibility and informed model selection.  
- The four pillars are **parameters**, **metrics**, **artifacts**, and **versioning**.  
- Tools like **MLflow**, **Weights & Biases**, or **TensorBoard** provide simple APIs to log these items.  
- Consistently logging every run turns chaotic trial‑and‑error into a data‑driven engineering process.  

## Practice
1. **Add a second hyper‑parameter** (e.g., batch size) to the code above and log it. Observe how the UI shows both parameters.  
2. **Compare two runs**: modify the learning rate to `0.001`, rerun the script, then use the MLflow UI to identify which learning rate gave higher validation accuracy.  
3. **Log a custom plot**: after training, create a Matplotlib figure of loss vs. epoch and log it with `mlflow.log_figure(fig, "loss_curve.png")`. Verify the image appears in the run’s artifacts.