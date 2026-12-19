## Learning objectives
- Identify the main components of a neural network architecture.  
- Understand the purpose of different layer types (input, hidden, output, activation, dropout, etc.).  
- Visualize how data flows through a network.  
- Write a tiny feed‑forward network in Python and explain each line.  

## Introduction
A neural network is a stack of **layers** that transform data step‑by‑step.  
Think of each layer as a small function: it receives numbers, does a simple computation, and passes the result to the next layer. By chaining many such functions we can model very complex relationships.

## Detailed explanation
1. **Input layer** – just a placeholder for the raw features (e.g., pixel values of an image). No computation happens here.  
2. **Hidden layers** – the “brain” of the network. Each hidden layer typically consists of:
   - **Linear (dense) transformation**: multiply inputs by a weight matrix **W** and add a bias vector **b**.  
   - **Activation function**: a non‑linear operation (ReLU, sigmoid, tanh…) that lets the network learn non‑linear patterns.  
3. **Output layer** – produces the final prediction. Its activation depends on the task (softmax for multi‑class classification, sigmoid for binary, linear for regression).  
4. **Special layers** – dropout (randomly zeroes some neurons during training), batch‑norm (stabilizes learning), convolution (for images), etc.  

Data flows forward:  

$$\mathbf{h}^{(1)} = \sigma\big(\mathbf{W}^{(1)}\mathbf{x} + \mathbf{b}^{(1)}\big)$$  
$$\mathbf{h}^{(2)} = \sigma\big(\mathbf{W}^{(2)}\mathbf{h}^{(1)} + \mathbf{b}^{(2)}\big)$$  
$$\dots$$  
$$\hat{\mathbf{y}} = f_{\text{out}}\big(\mathbf{W}^{(L)}\mathbf{h}^{(L-1)} + \mathbf{b}^{(L)}\big)$$  

where:
- $\mathbf{x}$ = input vector,
- $\mathbf{W}^{(l)}$, $\mathbf{b}^{(l)}$ = weights and biases of layer $l$,
- $\sigma$ = activation (e.g., ReLU: $\sigma(z)=\max(0,z)$),
- $f_{\text{out}}$ = output activation,
- $L$ = total number of layers.

## Real‑life example
Imagine a **spam‑filter** for emails.  
- **Input layer**: each email is turned into a vector of word frequencies (say 1,000 numbers).  
- **Hidden layers**: the network learns patterns like “many exclamation marks + the word *free* → higher spam score”.  
- **Output layer**: a single sigmoid neuron outputs a probability between 0 and 1 (spam vs. not‑spam).  

By adjusting the weights during training, the network captures subtle cues that a simple rule‑based filter would miss.

## Math
The core computation in a dense layer is:

$$\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$$  

- $\mathbf{x}\in\mathbb{R}^{n}$: input vector (size = number of incoming neurons).  
- $\mathbf{W}\in\mathbb{R}^{m\times n}$: weight matrix (rows = neurons in this layer, columns = inputs).  
- $\mathbf{b}\in\mathbb{R}^{m}$: bias vector (one bias per neuron).  
- $\mathbf{z}\in\mathbb{R}^{m}$: pre‑activation output.  

Then apply an activation, e.g., ReLU:

$$\mathbf{a} = \max(0,\mathbf{z})$$  

No heavy calculus is needed for this lesson; just matrix‑vector multiplication and a simple element‑wise non‑linearity.

## Code
Below is a minimal **PyTorch** feed‑forward network for the spam‑filter example.

```python
import torch
import torch.nn as nn

# 1. Define the network architecture
class SpamNet(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        # Linear layer: input -> hidden
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        # Activation: ReLU
        self.relu = nn.ReLU()
        # Linear layer: hidden -> output (single logit)
        self.fc2 = nn.Linear(hidden_dim, 1)
        # Output activation: Sigmoid for probability
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Pass through first linear layer
        x = self.fc1(x)          # x shape: (batch, hidden_dim)
        # Apply non‑linearity
        x = self.relu(x)         # zero out negatives
        # Second linear layer
        x = self.fc2(x)          # x shape: (batch, 1)
        # Convert logit to probability
        out = self.sigmoid(x)    # out in (0,1)
        return out

# 2. Instantiate the model
model = SpamNet(input_dim=1000, hidden_dim=64)

# 3. Dummy input: batch of 5 emails, each represented by 1000 features
dummy_emails = torch.randn(5, 1000)

# 4. Forward pass – get spam probabilities
probs = model(dummy_emails)
print(probs)   # tensor of shape (5,1) with values between 0 and 1
```

**Line‑by‑line explanation**
1. Import PyTorch modules.  
2. Create a subclass of `nn.Module` to hold our layers.  
3. `nn.Linear` builds a weight matrix and bias automatically.  
4. `nn.ReLU` is the activation function.  
5. `nn.Sigmoid` squashes the final output to a probability.  
6. In `forward`, data flows through the layers in order.  
7. Instantiate with 1,000 input features and 64 hidden neurons.  
8. Generate random data to simulate a batch of emails.  
9. Run the data through the network and print the resulting probabilities.

## Common mistakes
| Mistake | Why it hurts | Fix |
|---------|--------------|-----|
| Forgetting an activation between linear layers | The network becomes a single linear map → cannot learn non‑linear patterns. | Insert `ReLU`, `tanh`, etc. after each hidden linear layer. |
| Using the wrong output activation | E.g., softmax for binary classification leads to shape mismatches. | Use `Sigmoid` for one‑output binary tasks, `Softmax` for multi‑class. |
| Mismatched dimensions (weight shape vs. input size) | Runtime error “size mismatch”. | Ensure `nn.Linear(in_features, out_features)` matches the preceding layer’s output size. |
| Over‑stacking hidden layers for a tiny dataset | Leads to over‑fitting and unnecessary computation. | Start with 1–2 hidden layers; increase only if needed. |

## Key takeaways
- A neural network is a **stack of layers**: input → (linear + activation) × *n* → output.  
- **Weights** and **biases** are learned; **activations** give the network its expressive power.  
- The architecture (how many layers, how many neurons, which special layers) determines what the network can represent and how easy it is to train.  

## Practice
1. **Shape check**: If a layer has `nn.Linear(128, 32)`, what are the shapes of its weight matrix and bias vector? Write them out.  
2. **Activation swap**: Modify the code above to use `nn.Tanh()` instead of `ReLU`. What line(s) change?  
3. **Design task**: Sketch a three‑layer network (input, one hidden, output) for predicting house prices from 10 features. Specify the size of each layer and the appropriate output activation.