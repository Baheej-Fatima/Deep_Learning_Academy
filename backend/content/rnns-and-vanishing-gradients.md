## Learning objectives
- Understand what a Recurrent Neural Network (RNN) is and why it is used for sequence data.  
- Grasp the concept of **vanishing gradients** and how it harms learning in deep RNNs.  
- See a concrete real‑world scenario where vanishing gradients appear.  
- Follow the core math behind the problem, step by step.  
- Implement a tiny RNN in PyTorch and observe the gradient issue.  
- Identify common pitfalls and how to avoid them.  

---

## Introduction
When we work with data that has an order—words in a sentence, stock prices over days, or sensor readings over time—we need a model that can “remember” what happened earlier. A **Recurrent Neural Network (RNN)** does exactly that by feeding its own hidden state back into itself at each time step.  

However, training an RNN can be tricky. The error signal (the gradient) that we back‑propagate through many time steps often becomes **extremely small**. When the gradients vanish, the network stops learning long‑range dependencies. This lesson explains why this happens and what you can do about it.

---

## Detailed explanation
1. **RNN forward pass** – At each time step *t* the network receives an input vector $\mathbf{x}_t$ and updates its hidden state:  
   $$\mathbf{h}_t = \sigma(\mathbf{W}_{hh}\mathbf{h}_{t-1} + \mathbf{W}_{xh}\mathbf{x}_t + \mathbf{b})$$  
   where $\sigma$ is a non‑linear activation (e.g., $\tanh$), $\mathbf{W}_{hh}$ connects the previous hidden state to the current one, and $\mathbf{W}_{xh}$ connects the input.

2. **Back‑propagation through time (BPTT)** – To train the network we unroll it for *T* steps and compute gradients of the loss $L$ w.r.t. each weight. The gradient w.r.t. $\mathbf{W}_{hh}$ contains a product of Jacobians across time:  
   $$\frac{\partial L}{\partial \mathbf{W}_{hh}} = \sum_{t=1}^{T} \left( \frac{\partial L}{\partial \mathbf{h}_t} \prod_{k=t}^{1} \frac{\partial \mathbf{h}_k}{\partial \mathbf{h}_{k-1}} \right) \frac{\partial \mathbf{h}_t}{\partial \mathbf{W}_{hh}}$$  

3. **Why gradients vanish** – The term $\frac{\partial \mathbf{h}_k}{\partial \mathbf{h}_{k-1}}$ is roughly $\mathbf{W}_{hh}$ multiplied by the derivative of $\sigma$. If the largest singular value of $\mathbf{W}_{hh}$ is **< 1**, repeated multiplication makes the product shrink exponentially:  
   $$\left\| \prod_{k=1}^{t} \mathbf{W}_{hh} \right\| \approx \lambda_{\max}^t,\quad \lambda_{\max}<1$$  
   After a few dozen steps the gradient becomes close to zero → **vanishing gradient**.

4. **Consequences** – The network can still learn short‑range patterns (nearby time steps) but fails to capture long‑range dependencies such as “the sentiment of a paragraph depends on the first sentence”.

---

## Real-life example
Imagine a **customer support chatbot** that must answer a user’s question based on the entire conversation history. Early in the chat, the user says “I’m traveling to **Paris** next week.” Later, they ask “What’s the weather like there?” If the RNN’s gradients vanish, the model forgets the city name after a few turns, and it may answer about the weather in the wrong location. This illustrates why preserving information over many steps is crucial in industry applications.

---

## Math
The core math is the repeated multiplication of the same matrix (or its eigenvalues).  

- $\mathbf{W}_{hh}$: hidden‑to‑hidden weight matrix.  
- $\sigma'(z)$: derivative of the activation; for $\tanh$, $|\sigma'(z)| \le 1$.  
- $\lambda_{\max}$: largest absolute eigenvalue (or singular value) of $\mathbf{W}_{hh}$.  

If $|\lambda_{\max}| < 1$, then  
$$\| \lambda_{\max}^t \| \to 0 \quad \text{as } t \to \infty,$$  
causing the gradient to vanish. Conversely, if $|\lambda_{\max}| > 1$, gradients explode (the opposite problem).  

---

## Code
Below is a minimal PyTorch RNN that demonstrates the vanishing gradient on a synthetic task.

```python
import torch
import torch.nn as nn

# 1. Define a tiny RNN
class SimpleRNN(nn.Module):
    def __init__(self, input_size=1, hidden_size=5):
        super().__init__()
        self.rnn = nn.RNN(input_size, hidden_size, nonlinearity='tanh', batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)          # map hidden state to output

    def forward(self, x):
        # x shape: (batch, seq_len, input_size)
        out, _ = self.rnn(x)                         # out shape: (batch, seq_len, hidden)
        out = out[:, -1, :]                          # take last hidden state
        return self.fc(out)                         # final prediction

# 2. Create a dummy sequence: length 30, all zeros except a 1 at the first step
seq_len = 30
batch = 1
x = torch.zeros(batch, seq_len, 1)
x[0, 0, 0] = 1.0                                   # signal at time 0
y = torch.tensor([[1.0]])                         # target is 1 (we want the network to remember the first 1)

model = SimpleRNN()
criterion = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

# 3. Train for a few epochs and print gradient norm of hidden-to-hidden weights
for epoch in range(5):
    optimizer.zero_grad()
    pred = model(x)
    loss = criterion(pred, y)
    loss.backward()
    # Gradient norm of the recurrent weight matrix
    grad_norm = model.rnn.weight_hh_l0.grad.norm().item()
    print(f'Epoch {epoch+1}, loss={loss.item():.4f}, grad_norm={grad_norm:.6f}')
    optimizer.step()
```

**Line‑by‑line explanation**

1. Import PyTorch modules.  
2. `SimpleRNN` wraps `nn.RNN` (uses $\tanh$) and a linear layer to produce a scalar output.  
3. In `forward`, we feed the whole sequence, keep the last hidden state, and map it to the prediction.  
4. We build a sequence of length 30 where only the first element is `1`. The network must remember this value across 29 time steps.  
5. Use mean‑squared error loss and simple SGD.  
6. In each training step we compute gradients (`loss.backward()`) and print the norm of the recurrent weight gradient. You will see the norm quickly becomes tiny → vanishing gradient.

---

## Common mistakes
| Mistake | Why it hurts | Fix |
|---------|--------------|-----|
| Using $\tanh$ or $\sigma$ without any gating | Derivatives are ≤ 1, encouraging shrinkage. | Switch to **LSTM** or **GRU** which have gates that preserve gradients. |
| Initializing $\mathbf{W}_{hh}$ with very small random values | Makes $\lambda_{\max} \ll 1$ from the start. | Use **orthogonal** or **identity** initialization for recurrent weights. |
| Forgetting to **clip gradients** when they explode (the opposite of vanishing). | Training diverges. | Apply `torch.nn.utils.clip_grad_norm_`. |
| Unrolling too many steps in BPTT for a simple problem. | Unnecessary depth amplifies vanishing. | Use **truncated BPTT** (e.g., 20 steps). |

---

## Key takeaways
- RNNs propagate information through time via the hidden‑to‑hidden matrix $\mathbf{W}_{hh}$.  
- Repeated multiplication of a matrix with eigenvalues $<1$ makes gradients shrink exponentially → **vanishing gradients**.  
- Vanishing gradients prevent learning of long‑range dependencies, which is critical in many real applications (chatbots, language modeling, etc.).  
- Practical remedies: gated cells (LSTM/GRU), careful weight initialization, gradient clipping, and truncated BPTT.  

---

## Practice
1. **Experiment:** Change the activation in the code from `tanh` to `relu`. Run the training loop and observe the gradient norm. Explain what you see.  
2. **Math:** Show that for a scalar recurrent weight $w$ and $\tanh$ activation, the gradient after $t$ steps is approximately $w^t \cdot (1-\tanh^2(\cdot))^t$. Compute this for $w=0.5$ and $t=10$.  
3. **Implementation:** Replace the `nn.RNN` with `nn.LSTM` in the code above and verify that the gradient norm stays larger after the same number of epochs. Write a short paragraph on the difference you observe.