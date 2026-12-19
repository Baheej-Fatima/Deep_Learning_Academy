## Learning objectives
- Understand what **sequential data** is and why order matters.  
- Identify common types of sequential data in everyday life and industry.  
- Grasp the basic mathematical notation used to describe sequences.  
- Write a tiny Python script that creates and visualizes a simple sequence.  
- Recognize typical pitfalls when handling sequential data.

## Introduction
In many problems the data points are not independent; they come **one after another** and the next element often depends on the previous ones. This is called *sequential data*. Think of a sentence, a stock‑price chart, or the audio waveform of a spoken word. Unlike a static image where pixel values are unrelated, the value at time *t* can give clues about the value at time *t+1*.

## Detailed explanation
A sequence can be written as an ordered list  

$$\mathbf{x} = (x_1, x_2, \dots, x_T)$$  

where each $x_t$ is a data point observed at discrete time step $t$, and $T$ is the length of the sequence.  
Key properties:

| Property | Meaning |
|----------|---------|
| **Order** | $(x_1, x_2)$ is different from $(x_2, x_1)$. |
| **Variable length** | Different sequences can have different $T$. |
| **Temporal dependence** | $x_{t}$ may be statistically related to $x_{t-1}, x_{t-2}, …$ |

When we feed such data to a model, we must preserve this order. Simple models that treat each $x_t$ independently (e.g., a standard feed‑forward network) lose the temporal information, while *sequence models* (RNNs, LSTMs, Transformers) are designed to capture it.

## Real‑life example
**Predicting the next word while typing on a smartphone.**  
When you type “I love ___”, your phone suggests “pizza”, “music”, or “you”. The model looks at the *sequence of previously typed words* $(\text{I}, \text{love})$ and predicts the most likely next word. The order matters: “love I” would lead to a completely different suggestion. This everyday feature is built on sequential data processing.

## Math
To formalize prediction, we often write  

$$\hat{y}_{t} = f(x_{1}, x_{2}, \dots, x_{t})$$  

where $f$ is the sequence model and $\hat{y}_{t}$ is the model’s estimate for the next element (or a label) at time $t$.  
- $x_{i}$: input at step $i$ (could be a word embedding, a sensor reading, etc.).  
- $f$: a function that “remembers” past inputs, typically implemented with hidden states $h_t$.  
- $h_t = g(h_{t-1}, x_t)$: recurrence relation (e.g., in an RNN).  

No heavy calculus is required for this lesson; just understand that $h_t$ aggregates information from all previous steps.

## Code
Below is a minimal example using **NumPy** to create a sinusoidal sequence and plot it. The code is fully runnable.

```python
import numpy as np          # numerical operations
import matplotlib.pyplot as plt  # for visualisation

# 1. Define sequence length and time steps
T = 100                     # number of points in the sequence
t = np.arange(T)            # array [0, 1, ..., 99]

# 2. Generate a simple sinusoid: x_t = sin(0.1 * t)
x = np.sin(0.1 * t)         # element‑wise sine, creates the sequence

# 3. Plot the sequence to see the order
plt.figure(figsize=(6, 3))
plt.plot(t, x, marker='o')
plt.title('Simple sinusoidal sequence')
plt.xlabel('time step t')
plt.ylabel('x_t')
plt.grid(True)
plt.show()
```

**Explanation line by line**

1. `import numpy as np` – loads the NumPy library for array math.  
2. `import matplotlib.pyplot as plt` – loads the plotting library.  
3. `T = 100` – we will have 100 time steps.  
4. `t = np.arange(T)` – creates an array `[0, 1, …, 99]` representing time indices.  
5. `x = np.sin(0.1 * t)` – computes the sine of each time index, giving a smooth sequence.  
6. The `plt` block draws the sequence, showing how each point depends on its predecessor.

## Common mistakes
1. **Shuffling the data** – Randomly permuting a sequence destroys temporal information.  
2. **Padding incorrectly** – When batching variable‑length sequences, padding should be added *after* the real data, not in the middle.  
3. **Using a feed‑forward net without sequence handling** – This ignores order and yields poor performance on time‑dependent tasks.  

## Key takeaways
- Sequential data is an ordered list of observations where **order matters**.  
- Real‑world tasks like next‑word prediction rely on modeling these dependencies.  
- Mathematically we write a sequence as $\mathbf{x} = (x_1,\dots,x_T)$ and often predict $\hat{y}_t = f(x_{1:t})$.  
- Simple code can generate and visualise sequences; more advanced models (RNN, LSTM, Transformer) learn the function $f$.  
- Avoid shuffling, mishandling padding, and using models that ignore order.

## Practice
1. **Create a linear trend**: Write a NumPy script that generates a sequence $x_t = 0.5t + 2$ for $t = 0,\dots,49$ and plot it.  
2. **Reverse a sequence**: Given a list `seq = [3, 1, 4, 1, 5]`, write Python code that returns the reversed sequence while preserving the original list.  
3. **Identify sequence type**: For each of the following, state whether it is sequential data and why:  
   a) A set of independent medical images.  
   b) Daily temperature readings for a month.  
   c) Words in a paragraph.