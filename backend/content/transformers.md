## Learning objectives
- Understand the basic building blocks of a Transformer model.  
- Explain how self‑attention lets a model look at all words at once.  
- See a concrete real‑world use case of Transformers.  
- Follow the key equations that describe attention.  
- Write a tiny Transformer‑like layer in PyTorch.  
- Recognize common pitfalls when training Transformers.  

---

## Introduction  
Transformers are a family of neural networks that have become the default choice for language, vision, and many other tasks. Unlike recurrent networks, a Transformer processes an entire sequence **in parallel** and decides which parts of the sequence are important for each token by using *self‑attention*. This parallelism makes training fast and allows the model to capture long‑range dependencies.

---

## Detailed explanation  
1. **Embedding** – Convert each token (word, sub‑word, pixel patch, etc.) into a vector of size *d*.  
2. **Positional encoding** – Because the model looks at all tokens together, we add a small vector that tells the model *where* each token sits in the sequence.  
3. **Self‑attention** – For every token we compute three vectors:  
   - Query **Q** – what we are looking for.  
   - Key **K** – what each token *offers*.  
   - Value **V** – the information we will actually pass on.  
   The attention score between token *i* and token *j* is the dot product of their query and key, scaled and passed through a softmax.  
4. **Multi‑head** – We run several attention “heads” in parallel, each with its own Q, K, V matrices, and then concatenate the results. This lets the model attend to different aspects (syntax, semantics, etc.).  
5. **Feed‑forward network (FFN)** – After attention, each token passes through a small two‑layer MLP applied identically to all positions.  
6. **Residual connections & layer norm** – The input of each sub‑layer is added to its output (skip connection) and normalized, which stabilizes training.  

The whole stack (attention + FFN) is called a **Transformer encoder layer**. A decoder adds an extra cross‑attention that looks at encoder outputs.

---

## Real-life example  
*Email auto‑completion*: When you type “I will be there at …”, the model must decide whether you will write a time, a place, or something else. Self‑attention lets the model look at the whole sentence (“I will be there at”) and weigh the importance of each previous word when predicting the next one. The model learns that “at” often precedes a location or time, so it suggests “5 pm” or “the office”. This happens in real time on your phone because the Transformer processes the whole input in parallel, making it fast enough for interactive use.

---

## Math  
The core of self‑attention is:

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right) V
$$

- $Q \in \mathbb{R}^{n \times d_k}$: matrix of queries for *n* tokens.  
- $K \in \mathbb{R}^{n \times d_k}$: matrix of keys.  
- $V \in \mathbb{R}^{n \times d_v}$: matrix of values.  
- $d_k$ is the dimension of queries/keys (used for scaling).  
- $\text{softmax}$ is applied row‑wise, turning scores into probabilities that sum to 1.  

For multi‑head attention with $h$ heads:

$$
\text{MultiHead}(Q,K,V) = \text{Concat}(\text{head}_1,\dots,\text{head}_h)W^O
$$

where each head $i$ computes the single‑head attention with its own learned projections $W_i^Q, W_i^K, W_i^V$, and $W^O$ projects the concatenated result back to $d$.

---

## Code  
```python
import torch
import torch.nn as nn
import math

class TinySelfAttention(nn.Module):
    def __init__(self, d_model=32, n_head=4):
        super().__init__()
        assert d_model % n_head == 0
        self.d_k = d_model // n_head
        self.n_head = n_head

        # Linear projections for Q, K, V
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)

        # Output projection
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        batch, seq_len, _ = x.size()

        # Project and split into heads
        Q = self.W_q(x).view(batch, seq_len, self.n_head, self.d_k).transpose(1,2)
        K = self.W_k(x).view(batch, seq_len, self.n_head, self.d_k).transpose(1,2)
        V = self.W_v(x).view(batch, seq_len, self.n_head, self.d_k).transpose(1,2)

        # Scaled dot‑product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)   # (batch, n_head, seq_len, seq_len)
        attn = torch.softmax(scores, dim=-1)                               # probabilities
        context = torch.matmul(attn, V)                                     # (batch, n_head, seq_len, d_k)

        # Concatenate heads and project
        context = context.transpose(1,2).contiguous().view(batch, seq_len, -1)
        out = self.W_o(context)
        return out

# Quick test
x = torch.randn(2, 5, 32)          # 2 sentences, 5 tokens each, 32‑dim embeddings
layer = TinySelfAttention()
print(layer(x).shape)              # → torch.Size([2, 5, 32])
```
*Line‑by‑line*:  
1‑2 import PyTorch.  
4‑9 define a module with configurable model size and head count.  
11‑13 create linear layers that turn the input into Q, K, V.  
15‑16 reshape so each head gets its own slice of the dimension.  
19‑21 compute scaled dot‑product scores and turn them into attention weights.  
22‑23 apply the weights to V, giving the attended representation.  
26‑27 merge heads back and apply the final linear projection.  

---

## Common mistakes  
1. **Forgetting to scale** by $\sqrt{d_k}$ – leads to very large logits and a near‑one‑hot softmax, causing poor gradients.  
2. **Mismatched dimensions** when reshaping for multiple heads (e.g., using the wrong `view` order).  
3. **Skipping positional encodings** – the model then treats the sequence as a bag of words and cannot learn order.  
4. **Using too large a learning rate** – Transformers are sensitive; start with $1\!\times\!10^{-4}$ or lower.  

---

## Key takeaways  
- Transformers replace recurrence with self‑attention, enabling parallel processing of sequences.  
- Queries, keys, and values are linear projections of the same input; attention scores are softmax‑scaled dot products.  
- Multi‑head attention lets the model capture different relationships simultaneously.  
- Positional information must be added explicitly.  
- A minimal self‑attention layer can be written in ~20 lines of PyTorch.  

---

## Practice  
1. **Shape check**: Given an input tensor of shape `(batch=3, seq_len=7, d_model=64)` and `n_head=8`, what will be the shape of the tensor after the `view` and `transpose` operations for Q?  
2. **Implement** a positional encoding function (sinusoidal or learnable) and add it to the `TinySelfAttention` example. Verify that the output changes when you shuffle token order.  
3. **Experiment**: Train the tiny attention layer on a synthetic task—predict the next token in a repeating pattern like `A B C A B C …`. Report how many epochs are needed for >90 % accuracy with learning rate `1e-4`.