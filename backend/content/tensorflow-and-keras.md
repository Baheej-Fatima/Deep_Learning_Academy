## Learning objectives
- Understand what TensorFlow and Keras are and how they relate.  
- Build a simple neural network with Keras’s high‑level API.  
- Know how to compile, train, and evaluate a model.  
- Recognize common pitfalls when starting with these frameworks.  

## Introduction  
TensorFlow is an open‑source library developed by Google for numerical computation and large‑scale machine learning.  
Keras started as an independent high‑level library that makes building neural networks **very** easy. Since TensorFlow 2.x, Keras is the official high‑level API inside TensorFlow (`tf.keras`). Think of TensorFlow as the **engine** that does the heavy lifting (GPU kernels, automatic differentiation, distributed training) and Keras as the **dashboard** that lets you design models quickly.

## Detailed explanation  
1. **Tensors** – the basic data structure. A tensor is just a multi‑dimensional array (like a NumPy array) that can live on a CPU or GPU.  
2. **Computational graph** – TensorFlow builds a graph of operations (add, multiply, convolution, …). When you call `model.fit`, TensorFlow automatically runs the graph forward (prediction) and backward (gradient computation).  
3. **Layers** – Keras provides ready‑made layers (`Dense`, `Conv2D`, `LSTM`, …). Stacking layers creates the graph for you.  
4. **Model** – a Keras `Model` is a container that knows its inputs, outputs, loss function, optimizer, and metrics.  
5. **Compilation** – you tell the model *what* to minimize (loss) and *how* to update weights (optimizer).  
6. **Training** – `fit` runs over the data for a number of epochs, automatically handling batching and gradient updates.  
7. **Evaluation & prediction** – `evaluate` returns loss/metrics on a test set; `predict` returns raw outputs.

## Real‑life example  
Imagine a retail company that wants to predict whether a customer will buy a product after seeing an online ad.  
- **Input features**: age, time spent on site, number of previous purchases, etc. (numeric vectors).  
- **Output**: probability of purchase (0 = no, 1 = yes).  

Using TensorFlow + Keras, the data scientist can quickly prototype a binary‑classification network, train it on historical ad‑click data, and then deploy the saved model to a web service that scores new visitors in real time. The whole pipeline—from data preprocessing to model serving—relies on the same TensorFlow ecosystem.

## Math  
For binary classification we often use **binary cross‑entropy** loss:

$$
\mathcal{L}(y, \hat{y}) = -\big[ y \log(\hat{y}) + (1-y)\log(1-\hat{y}) \big]
$$

- $y \in \{0,1\}$ is the true label.  
- $\hat{y} \in (0,1)$ is the model’s predicted probability (output of a sigmoid activation).  

The optimizer (e.g., Adam) updates each weight $w$ by

$$
w \leftarrow w - \eta \, \frac{\partial \mathcal{L}}{\partial w}
$$

where $\eta$ is the learning rate.

## Code  
```python
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np

# 1️⃣ Generate dummy data (1000 samples, 10 features)
np.random.seed(0)
X = np.random.randn(1000, 10).astype(np.float32)
y = (np.sum(X, axis=1) > 0).astype(np.float32)  # simple rule for labels

# 2️⃣ Build a very small model
model = keras.Sequential([
    layers.Dense(16, activation='relu', input_shape=(10,)),  # hidden layer
    layers.Dense(1, activation='sigmoid')                  # output layer
])

# 3️⃣ Compile: choose loss and optimizer
model.compile(
    loss='binary_crossentropy',      # matches the math above
    optimizer='adam',                # adaptive learning rate
    metrics=['accuracy']
)

# 4️⃣ Train the model
model.fit(X, y, epochs=5, batch_size=32, verbose=1)

# 5️⃣ Evaluate on the same data (just for demo)
loss, acc = model.evaluate(X, y, verbose=0)
print(f"Loss: {loss:.4f}, Accuracy: {acc:.4f}")
```
**Line‑by‑line explanation**  
1. Import TensorFlow and Keras utilities.  
2. Create synthetic data: 1 000 examples, each with 10 numeric features.  
3. Labels `y` are 1 if the sum of features is positive, otherwise 0.  
4. Define a `Sequential` model – a linear stack of layers.  
5. First `Dense` layer has 16 neurons, ReLU activation, and expects 10‑dim input.  
6. Second `Dense` layer outputs a single value passed through `sigmoid` to obtain a probability.  
7. `compile` tells the model to minimize binary cross‑entropy using the Adam optimizer and to track accuracy.  
8. `fit` runs training for 5 epochs with mini‑batches of size 32.  
9. `evaluate` returns final loss and accuracy; we print them.

The code runs on CPU by default and requires only `tensorflow` (≈ 120 MB) installed.

## Common mistakes  
| Mistake | Why it happens | Fix |
|--------|----------------|-----|
| Forgetting to scale inputs | Large raw values can cause exploding gradients. | Standardize (zero mean, unit variance) or use `tf.keras.layers.Normalization`. |
| Using the wrong loss for the task | E.g., `categorical_crossentropy` for binary output. | Match loss to output activation (`binary_crossentropy` + `sigmoid`, `sparse_categorical_crossentropy` + `softmax`). |
| Not setting a validation split | Over‑fitting goes unnoticed. | Pass `validation_split=0.2` to `fit` or provide a separate validation set. |
| Ignoring the batch dimension | Supplying a single sample without shape `(1, features)`. | Always keep batch axis, even for one sample. |
| Assuming `model.predict` returns class labels | It returns probabilities. | Apply a threshold, e.g., `(model.predict(x) > 0.5).astype(int)`. |

## Key takeaways  
- TensorFlow provides the computation engine; Keras is the user‑friendly API on top of it.  
- A Keras model is defined by stacking layers, then compiling with a loss and optimizer.  
- Training (`fit`) handles forward and backward passes automatically.  
- Always align activation, loss, and output shape.  

## Practice  
1. **Modify the network**: Add a second hidden layer with 8 neurons and ReLU activation. Retrain and report the new accuracy.  
2. **Change the task**: Turn the problem into a 3‑class classification by generating labels `0,1,2` (e.g., based on the sum of features). Adjust the output layer, loss, and metrics accordingly.  
3. **Add validation**: Re‑run the original code but include `validation_split=0.2` in `fit`. Plot (or print) the training vs. validation loss per epoch to observe over‑fitting.