## Learning objectives
- Understand what a biological neuron is and how it processes information.  
- Learn the basic components of an artificial (artificial intelligence) neuron.  
- See the similarities and key differences between the two types of neurons.  
- Be able to write a tiny artificial neuron in Python and interpret its output.  

## Introduction
When you hear the word *neuron*, you might picture a brain cell firing electrical signals. In the 1950s, researchers tried to copy that behavior with simple mathematical units called **artificial neurons**. Although the two are inspired by the same idea—receiving inputs, processing them, and sending an output—they work in very different ways. This lesson walks you through both, side‑by‑side, so you can see why the artificial version is useful for computers.

## Detailed explanation
### Biological neuron
1. **Dendrites** – thin branches that collect chemical signals from other neurons.  
2. **Cell body (soma)** – integrates the incoming signals.  
3. **Axon** – a long cable that carries the result away.  
4. **Synapse** – the junction where the axon meets another neuron’s dendrite; neurotransmitters are released here.

When enough excitatory signals arrive, the cell’s membrane potential crosses a **threshold** and an **action potential** (a spike) travels down the axon.

### Artificial neuron (also called a perceptron or unit)
1. **Inputs** – numbers \(x_1, x_2, \dots, x_n\) (analogous to dendrites).  
2. **Weights** – parameters \(w_1, w_2, \dots, w_n\) that scale each input (like synaptic strength).  
3. **Bias** – a constant term \(b\) that shifts the activation threshold.  
4. **Summation** – compute \(z = \sum_{i=1}^{n} w_i x_i + b\).  
5. **Activation function** – a simple non‑linear rule (e.g., sigmoid, ReLU) that turns \(z\) into the output \(a\).

The artificial neuron does **not** fire spikes; it produces a single numeric output each time it is evaluated.

## Real‑life example
Imagine a **smart thermostat** that decides whether to turn the heating on.  
- **Biological analogy:** Your brain receives temperature signals from skin receptors (dendrites), weighs them against comfort memories (synaptic strengths), and decides to shiver or sweat (action potential).  
- **Artificial analogy:** The thermostat reads three sensors (outside temperature, inside temperature, time of day). Each sensor value is multiplied by a learned weight, a bias is added, and the result passes through a sigmoid function that outputs a number between 0 and 1. If the output > 0.5, the heater turns on.  

Seeing the thermostat’s decision as a single “neuron” helps you grasp how many such units can be stacked to solve more complex tasks (e.g., voice assistants).

## Math
The core computation of an artificial neuron is:

\[
a = \sigma\!\left(\underbrace{\sum_{i=1}^{n} w_i x_i}_{\text{weighted sum}} \;+\; b\right)
\]

- \(x_i\) – input value \(i\) (e.g., sensor reading).  
- \(w_i\) – weight for input \(i\) (learned during training).  
- \(b\) – bias term (shifts the activation threshold).  
- \(\sigma(\cdot)\) – activation function; for this lesson we use the **sigmoid** \(\sigma(z)=\frac{1}{1+e^{-z}}\), which squashes any real number into the interval \([0,1]\).  

No heavy calculus is required to understand this formula; just think of it as “multiply, add, then squeeze”.

## Code
Below is a minimal, runnable example using **NumPy** that implements one sigmoid neuron.

```python
import numpy as np

def sigmoid(z):
    """Sigmoid activation: maps any real number to (0, 1)."""
    return 1 / (1 + np.exp(-z))

# 1️⃣ Inputs (e.g., three sensor readings)
x = np.array([22.0, 19.5, 14.0])   # outside, inside, hour of day (scaled)

# 2️⃣ Weights – start with random values
w = np.array([0.3, -0.2, 0.05])

# 3️⃣ Bias
b = -1.0

# 4️⃣ Weighted sum + bias
z = np.dot(w, x) + b   # dot product = Σ w_i * x_i

# 5️⃣ Output after activation
a = sigmoid(z)

print(f"Weighted sum (z): {z:.3f}")
print(f"Neuron output (a): {a:.3f}")
```

**Line‑by‑line explanation**

1. Import NumPy for vector operations.  
2. Define the sigmoid function.  
3. Create a NumPy array `x` containing three example inputs.  
4. Choose three weights `w`; they can be positive or negative.  
5. Set a bias `b`.  
6. Compute the weighted sum `z` using `np.dot` (dot product) and add the bias.  
7. Apply the sigmoid to obtain the final output `a`.  
8. Print both intermediate and final results.

Running this script prints a number between 0 and 1, which you could interpret as the probability that the heater should turn on.

## Common mistakes
| Mistake | Why it happens | How to avoid it |
|---------|----------------|-----------------|
| Forgetting the bias term | Bias is easy to overlook because it has no associated input. | Always add `b` after the dot product. |
| Using raw sensor values that are far from each other | Large differences cause one input to dominate. | **Normalize** or **scale** inputs (e.g., min‑max scaling). |
| Choosing an activation function that never saturates (e.g., linear) for deep networks | The network loses the ability to model non‑linear patterns. | Start with sigmoid or ReLU for hidden layers. |
| Mixing up weight and input order in `np.dot` | Leads to shape mismatches or wrong calculations. | Keep dimensions consistent: `w.shape == x.shape`. |

## Key takeaways
- Biological neurons fire spikes; artificial neurons compute a weighted sum and apply a simple function.  
- Both have *inputs*, *weights* (synaptic strength), and a *threshold* (bias).  
- The artificial version is a mathematical abstraction that can be stacked to form deep networks.  
- Understanding the single‑neuron math makes the later topics of back‑propagation and network architecture much easier.  

## Practice
1. **Manual calculation**  
   Given inputs `x = [0.5, 2.0]`, weights `w = [1.0, -0.5]`, and bias `b = 0.2`, compute the neuron output using a sigmoid activation. Show each step on paper.

2. **Code tweak**  
   Modify the provided Python code so that the activation function is **ReLU** (`max(0, z)`). Run it and note how the output changes for the same inputs.

3. **Normalization experiment**  
   Create two input vectors: `x1 = [100, 0.1]` and `x2 = [1, 1]`. Use the same random weights and bias, compute the outputs with sigmoid, and observe the difference. Then normalize both vectors to have values between 0 and 1 and recompute. Write a short paragraph explaining the effect of scaling.