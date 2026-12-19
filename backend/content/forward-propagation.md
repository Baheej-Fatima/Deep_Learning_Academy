## Learning objectives
- Understand what **forward propagation** is and why it is the first step in a neural network’s computation.  
- Identify the role of inputs, weights, biases, activation functions, and outputs.  
- Follow the step‑by‑step calculations for a single layer and for a tiny network.  
- Write a minimal forward‑propagation routine in Python (NumPy).  

## Introduction
When a neural network receives data (e.g., a picture, a sensor reading, or a text vector), it must turn that raw input into a prediction. The process that turns inputs into outputs, layer by layer, is called **forward propagation** (sometimes just “the forward pass”). Think of it as a pipeline: data enters, gets transformed by each stage, and finally exits as the network’s answer.

## Detailed explanation
1. **Input vector** $\mathbf{x}$ – the raw numbers you feed the network.  
2. **Weights** $\mathbf{W}$ – a matrix that tells the network how strongly each input influences each neuron.  
3. **Biases** $\mathbf{b}$ – a vector added after the weighted sum; it lets the neuron fire even when inputs are zero.  
4. **Linear combination**: compute $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$.  
5. **Activation function** $a(\cdot)$ – a non‑linear function (e.g., ReLU, sigmoid) applied element‑wise to $\mathbf{z}$, giving the layer’s output $\mathbf{a}=a(\mathbf{z})$.  
6. Pass $\mathbf{a}$ to the next layer and repeat until the final layer produces the network’s prediction $\hat{y}$.

Each layer repeats steps 2‑5, using the previous layer’s output as its new input.

## Real‑life example
Imagine a **spam‑filter** that decides whether an email is spam or not.  
- The email is first turned into a numeric vector $\mathbf{x}$ (e.g., counts of certain keywords).  
- The first layer of the network weighs each keyword differently (weights $\mathbf{W}^{(1)}$) and adds a bias $\mathbf{b}^{(1)}$.  
- After applying a sigmoid activation, the network produces a “spam‑likelihood” for each hidden neuron.  
- A second layer combines those hidden signals into a single number $\hat{y}$, again using weights $\mathbf{W}^{(2)}$, bias $\mathbf{b}^{(2)}$, and a sigmoid.  
If $\hat{y}>0.5$, the email is flagged as spam. Forward propagation is exactly the series of calculations that turn the raw word counts into that final probability.

## Math
For a **single layer** with $n_{\text{in}}$ inputs and $n_{\text{out}}$ neurons:

$$
\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}, \qquad
\mathbf{a} = a(\mathbf{z})
$$

- $\mathbf{x}\in\mathbb{R}^{n_{\text{in}}}$ – input vector.  
- $\mathbf{W}\in\mathbb{R}^{n_{\text{out}}\times n_{\text{in}}}$ – weight matrix.  
- $\mathbf{b}\in\mathbb{R}^{n_{\text{out}}}$ – bias vector.  
- $a(\cdot)$ – activation function applied element‑wise (e.g., ReLU: $a(z)=\max(0,z)$).  

For a **two‑layer network**:

$$
\begin{aligned}
\mathbf{z}^{(1)} &= \mathbf{W}^{(1)}\mathbf{x} + \mathbf{b}^{(1)} \\
\mathbf{a}^{(1)} &= a^{(1)}(\mathbf{z}^{(1)}) \\
\mathbf{z}^{(2)} &= \mathbf{W}^{(2)}\mathbf{a}^{(1)} + \mathbf{b}^{(2)} \\
\hat{y} &= a^{(2)}(\mathbf{z}^{(2)})
\end{aligned}
$$

## Code
Below is a minimal forward‑propagation example using **NumPy** for a network with one hidden layer (ReLU activation) and a sigmoid output.

```python
import numpy as np

def relu(z):
    """ReLU activation: max(0, z) applied element‑wise."""
    return np.maximum(0, z)

def sigmoid(z):
    """Sigmoid activation: 1 / (1 + e^{-z}) applied element‑wise."""
    return 1 / (1 + np.exp(-z))

# ----- 1. Define dimensions -----
n_input = 3          # three features
n_hidden = 4         # four neurons in hidden layer
n_output = 1         # single prediction (e.g., probability)

# ----- 2. Randomly initialise weights & biases -----
np.random.seed(0)    # for reproducibility
W1 = np.random.randn(n_hidden, n_input)   # shape (4,3)
b1 = np.random.randn(n_hidden, 1)         # shape (4,1)
W2 = np.random.randn(n_output, n_hidden)  # shape (1,4)
b2 = np.random.randn(n_output, 1)         # shape (1,1)

# ----- 3. Input vector (column vector) -----
x = np.array([[0.5], [ -1.2], [3.3]])       # shape (3,1)

# ----- 4. Forward propagation -----
z1 = W1 @ x + b1          # linear combo for hidden layer
a1 = relu(z1)             # apply ReLU
z2 = W2 @ a1 + b2         # linear combo for output layer
y_hat = sigmoid(z2)       # final prediction

print("Network output:", y_hat.squeeze())
```

**Line‑by‑line explanation**

1. Import NumPy for matrix operations.  
2. Define `relu` and `sigmoid` functions (the activations).  
3. Set the number of neurons in each layer.  
4. Initialise weight matrices (`W1`, `W2`) and bias vectors (`b1`, `b2`) with random numbers.  
5. Create an example input column vector `x`.  
6. Compute the hidden layer’s linear part `z1 = W1·x + b1`.  
7. Apply ReLU to obtain hidden activations `a1`.  
8. Compute the output layer’s linear part `z2 = W2·a1 + b2`.  
9. Apply sigmoid to get the final probability `y_hat`.  

Running the script prints a single number between 0 and 1 – the network’s prediction.

## Common mistakes
| Mistake | Why it happens | How to fix it |
|---------|----------------|---------------|
| Forgetting to add the bias term | Easy to overlook `+ b` when copying formulas | Always write `z = W @ x + b` explicitly |
| Using row vectors instead of column vectors | NumPy broadcasting can hide shape mismatches | Keep inputs as shape `(n, 1)` and check matrix dimensions |
| Applying activation to the wrong variable | Accidentally applying ReLU to the output layer | Remember: each layer has its own activation; output often uses sigmoid or softmax |
| Not converting data to `float` | Integer inputs cause integer division in some activations | Use `x.astype(float)` or define inputs with decimal points |

## Key takeaways
- Forward propagation is a deterministic sequence of linear transformations followed by non‑linear activations.  
- Every layer computes $ \mathbf{z}= \mathbf{W}\mathbf{x}+ \mathbf{b}$ then $ \mathbf{a}=a(\mathbf{z})$.  
- The output of one layer becomes the input of the next; the final output is the network’s prediction.  
- Implementing it correctly requires careful handling of matrix shapes and bias addition.

## Practice
1. **Manual calculation**:  
   Given $\mathbf{x} = [1, 2]^T$, $\mathbf{W} = \begin{bmatrix}1 & -1 \\ 0.5 & 2\end{bmatrix}$, $\mathbf{b} = [0, 1]^T$, and ReLU activation, compute the layer’s output $\mathbf{a}$ by hand.

2. **Code modification**:  
   Change the activation of the hidden layer in the provided code from ReLU to **tanh** (`np.tanh`). Run the script and observe how the output changes for the same random weights.

3. **Shape debugging**:  
   Write a function `forward(x, W, b, act)` that returns `act(W @ x + b)`. Intentionally pass a mismatched `W` (e.g., shape `(3,3)` while `x` has size `2`). Observe the error message and then correct the dimensions. Explain why the error occurred.