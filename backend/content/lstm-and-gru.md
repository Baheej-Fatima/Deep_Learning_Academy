## Learning objectives
- Understand why standard RNNs struggle with long‑range dependencies.  
- Learn the internal structure of **LSTM** (Long Short‑Term Memory) and **GRU** (Gated Recurrent Unit).  
- Be able to write a tiny LSTM/GRU model in PyTorch (or Keras) and interpret its output.  
- Recognize common pitfalls when training sequence models.

## Introduction
Recurrent Neural Networks (RNNs) process data one step at a time, keeping a hidden state that “remembers” the past. In practice, simple RNNs forget quickly because gradients either explode or vanish during back‑propagation through time. **LSTM** and **GRU** are two gated architectures that solve this problem by controlling how information flows inside the hidden state.

## Detailed explanation
Both LSTM and GRU add *gates*—learnable sigmoid layers—that decide **what to keep**, **what to discard**, and **what to add** at each time step.

| Component | LSTM | GRU |
|-----------|------|-----|
| Gates | input, forget, output | reset, update |
| Cell state | separate vector **c** | no separate cell; hidden state plays both roles |
| Complexity | more parameters | fewer parameters |

The gates are computed from the current input **xₜ** and the previous hidden state **hₜ₋₁** (and for LSTM also the previous cell **cₜ₋₁**). The sigmoid function $\sigma(\cdot)$ squashes values to $[0,1]$, acting like a soft switch.

## Real‑life example
Imagine you are reading a news article and trying to decide whether it mentions **climate change**. Early in the article you may see the word “temperature”, later you see “policy”. An LSTM can *remember* the early word through its cell state while still processing later words, allowing it to combine information from distant parts of the text. A GRU does the same but with fewer knobs, making it faster for mobile apps that need on‑device sentiment analysis.

## Math
### LSTM equations
\[
\begin{aligned}
i_t &= \sigma(W_i x_t + U_i h_{t-1} + b_i) &&\text{(input gate)}\\
f_t &= \sigma(W_f x_t + U_f h_{t-1} + b_f) &&\text{(forget gate)}\\
o_t &= \sigma(W_o x_t + U_o h_{t-1} + b_o) &&\text{(output gate)}\\
\tilde{c}_t &= \tanh(W_c x_t + U_c h_{t-1} + b_c) &&\text{(candidate cell)}\\
c_t &= f_t \odot c_{t-1} + i_t \odot \tilde{c}_t &&\text{(new cell)}\\
h_t &= o_t \odot \tanh(c_t) &&\text{(new hidden state)}
\end{aligned}
\]

- $x_t$: input vector at time $t$  
- $h_{t-1}$: previous hidden state  
- $c_{t-1}$: previous cell state  
- $W$, $U$, $b$: learnable weight matrices and biases  
- $\sigma$: sigmoid, $\tanh$: hyperbolic tangent, $\odot$: element‑wise product  

### GRU equations
\[
\begin{aligned}
z_t &= \sigma(W_z x_t + U_z h_{t-1} + b_z) &&\text{(update gate)}\\
r_t &= \sigma(W_r x_t + U_r h_{t-1} + b_r) &&\text{(reset gate)}\\
\tilde{h}_t &= \tanh(W_h x_t + U_h (r_t \odot h_{t-1}) + b_h) &&\text{(candidate)}\\
h_t &= (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t &&\text{(new hidden state)}
\end{aligned}
\]

The update gate $z_t$ decides how much of the old hidden state to keep, while the reset gate $r_t$ controls how much past information to forget when creating the candidate $\tilde{h}_t$.

## Code
Below is a minimal PyTorch example that builds a one‑layer LSTM to predict the next number in a simple integer sequence.

```python
import torch
import torch.nn as nn

# 1. Define the model
class SimpleLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=8, output_size=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc   = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # x shape: (batch, seq_len, input_size)
        out, _ = self.lstm(x)          # out: (batch, seq_len, hidden_size)
        out = out[:, -1, :]            # take the last time step
        return self.fc(out)            # map to output size

# 2. Create dummy data: sequence 0,1,2 -> target 3, etc.
seq = torch.arange(0, 10, dtype=torch.float32).view(-1, 3, 1)   # (batch=3, seq_len=3, 1)
target = torch.arange(3, 13, dtype=torch.float32).view(-1, 1)  # (batch=3, 1)

# 3. Instantiate, loss, optimizer
model = SimpleLSTM()
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# 4. Train for a few epochs
for epoch in range(200):
    optimizer.zero_grad()
    pred = model(seq)               # forward pass
    loss = criterion(pred, target)  # compute loss
    loss.backward()                 # back‑prop
    optimizer.step()                # update weights

print('Predicted next numbers:', model(seq).detach().numpy().flatten())
```

**Line‑by‑line explanation**

1. Import PyTorch modules.  
2. Define `SimpleLSTM` with one LSTM layer (`hidden_size=8`) and a linear layer to produce the final scalar output.  
3. In `forward`, `self.lstm` returns the whole sequence; we keep only the last hidden state (`out[:, -1, :]`).  
4. Prepare a tiny dataset: each input is three consecutive integers, target is the next integer.  
5. Use mean‑squared error loss and Adam optimizer.  
6. Run a short training loop; after training the model predicts numbers close to the true next values.

## Common mistakes
| Mistake | Why it hurts | Fix |
|---------|--------------|-----|
| Forgetting to set `batch_first=True` when your data is shaped `(batch, seq, dim)` | PyTorch will interpret dimensions incorrectly, leading to shape errors. | Always match the `batch_first` flag to your tensor layout. |
| Using a single‑step loss instead of the last step for many‑to‑many tasks | The model may learn to predict the *next* step at every time, which is unnecessary for next‑step prediction. | Choose the appropriate loss target (last hidden state vs. all steps). |
| Initializing hidden state to zeros every batch without reason | Prevents the network from learning long‑range dependencies across batches. | Either keep hidden state between batches (stateful RNN) or explicitly reset when sequences are unrelated. |
| Over‑parameterizing GRU when LSTM would suffice (or vice‑versa) | More parameters → longer training, higher over‑fit risk. | Start with GRU for quick prototypes; switch to LSTM if you need finer control over memory. |

## Key takeaways
- LSTM and GRU add gating mechanisms that let the network decide **what to remember** and **what to forget**, solving the vanishing‑gradient problem of vanilla RNNs.  
- LSTM has three gates and a separate cell state; GRU merges some gates, making it lighter but still powerful.  
- Both are drop‑in replacements for an `nn.RNN` layer in most libraries.  
- Choose GRU for speed and fewer parameters; choose LSTM when you need more expressive memory control.

## Practice
1. **Shape check**: Given a tensor `x` of shape `(32, 10, 5)` (batch, sequence length, features), write the PyTorch code to feed it through a two‑layer GRU with hidden size 16 and obtain the hidden state of the last time step.  
2. **Gate intuition**: In an LSTM, if the forget gate $f_t$ outputs values close to 1 and the input gate $i_t$ outputs values close to 0 for many steps, what behavior does the cell state exhibit? Explain in one sentence.  
3. **Experiment**: Modify the code example above to use a `nn.GRU` instead of `nn.LSTM`. Report whether training converges faster, slower, or about the same on the same tiny dataset. (You don’t need to run it; just describe the expected change.)