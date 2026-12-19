## Learning objectives
- Understand what **self‑attention** is and why it is useful in deep learning.  
- Grasp the intuition behind queries, keys, and values.  
- Follow the simple mathematical formulation of scaled dot‑product attention.  
- Implement a tiny self‑attention layer from scratch in PyTorch.  
- Identify common pitfalls when using self‑attention.

## Introduction
Self‑attention is a mechanism that lets a neural network look at **all parts of a sequence at once** and decide which parts are most relevant to each other.  
Unlike a traditional recurrent network that processes tokens one after another, self‑attention treats the whole sequence as a set and computes relationships between every pair of tokens in parallel. This parallelism is the key to the speed and performance of modern models such as the Transformer.

## Detailed explanation
Imagine you have a sentence:  

`The cat sat on the mat.`  

For the word *“sat”* we might want to know which other words help us understand its meaning. In self‑attention, each word creates three vectors:

| Vector | Purpose |
|--------|---------|
| **Query (Q)** | What this word is looking for in other words. |
| **Key (K)**   | How this word can be found by others. |
| **Value (V)** | The information the word contributes to the output. |

The attention score between two words is the similarity of the query of the first word with the key of the second word. Higher similarity → stronger influence. After computing scores for all pairs, we turn them into probabilities with a softmax, then take a weighted sum of the values. The result is a new representation for each word that already contains information from the whole sentence.

## Real‑life example
**Customer support ticket routing**  
A company receives many support tickets. Each ticket contains several fields: *subject*, *description*, *category*, *priority*, etc. To decide which department should handle a ticket, we need to understand how each field relates to the others.  

Using self‑attention, the model can let the *description* “query” the *category* and *priority* “keys” to see which department’s expertise aligns best. The resulting representation combines all fields, allowing a simple classifier to make an accurate routing decision. This shows how self‑attention fuses information from different parts of a single data point.

## Math
The core operation is **scaled dot‑product attention**:

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V
$$

- $Q \in \mathbb{R}^{n \times d_k}$ : matrix of queries (one row per token).  
- $K \in \mathbb{R}^{n \times d_k}$ : matrix of keys.  
- $V \in \mathbb{R}^{n \times d_v}$ : matrix of values.  
- $n$ : sequence length (number of tokens).  
- $d_k$ : dimensionality of queries/keys.  
- $d_v$ : dimensionality of values (often $d_v = d_k$).  

Steps:
1. Compute the dot product $QK^{\top}$ → an $n \times n$ matrix of raw scores.  
2. Scale by $\sqrt{d_k}$ to keep gradients stable.  
3. Apply softmax row‑wise to obtain attention weights that sum to 1.  
4. Multiply the weights by $V$ to get the final attended representations.

## Code
Below is a minimal self‑attention layer in **PyTorch**. It works on a batch of sequences with a fixed embedding size.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleSelfAttention(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        # Linear layers to create Q, K, V from the same input
        self.W_q = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_k = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_v = nn.Linear(embed_dim, embed_dim, bias=False)

    def forward(self, x):
        """
        x: Tensor of shape (batch, seq_len, embed_dim)
        """
        Q = self.W_q(x)                     # (batch, seq_len, embed_dim)
        K = self.W_k(x)                     # (batch, seq_len, embed_dim)
        V = self.W_v(x)                     # (batch, seq_len, embed_dim)

        # Compute raw attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1))   # (batch, seq_len, seq_len)

        # Scale
        d_k = Q.size(-1)
        scores = scores / torch.sqrt(torch.tensor(d_k, dtype=torch.float32))

        # Softmax to get weights
        attn_weights = F.softmax(scores, dim=-1)        # (batch, seq_len, seq_len)

        # Weighted sum of values
        out = torch.matmul(attn_weights, V)             # (batch, seq_len, embed_dim)
        return out, attn_weights
```

**Line‑by‑line explanation**

1. Import PyTorch modules.  
2. Define a module `SimpleSelfAttention` that takes the embedding dimension `embed_dim`.  
3‑5. Create three linear projections (no bias) that turn the input into queries, keys, and values.  
7. `forward` receives a tensor `x` shaped `(batch, seq_len, embed_dim)`.  
9‑11. Compute $Q$, $K$, $V$ by linear projection.  
14. `torch.matmul` multiplies each query vector with all key vectors, giving a score matrix for every token pair.  
17. Divide by $\sqrt{d_k}$ for stability.  
20. Apply softmax along the last dimension to obtain attention probabilities.  
23. Multiply the weights by the value matrix to produce the attended output.  
24. Return both the new representations and the attention map (useful for inspection).

## Common mistakes
1. **Forgetting the scaling factor** – omitting $\sqrt{d_k}$ can cause extremely large logits, leading to saturated softmax and poor gradients.  
2. **Mismatched dimensions** – $Q$, $K$, and $V$ must share the same sequence length; otherwise matrix multiplication fails.  
3. **Applying softmax on the wrong axis** – the softmax must be row‑wise (each query’s distribution over all keys).  
4. **Using bias in Q/K projections** – not wrong, but the original Transformer paper used bias‑free linear layers; adding bias changes the learned similarity slightly.

## Key takeaways
- Self‑attention lets each element of a sequence gather information from every other element in one parallel step.  
- Queries, keys, and values are linear projections of the same input; their dot‑product similarity drives the attention weights.  
- The scaled dot‑product formula is simple yet powerful; it underlies the whole Transformer architecture.  
- Implementing it from scratch is only a few lines of code, but careful handling of dimensions and scaling is essential.

## Practice
1. **Shape check**: Given a batch tensor `x` of shape `(32, 10, 64)`, what are the shapes of `Q`, `K`, `V`, the raw score matrix, and the final output after the attention layer? Write them out.  
2. **Scaling effect**: Write a short script that computes softmax of a vector `[2.0, 2.0, 2.0]` with and without dividing by $\sqrt{d_k}=4$. Observe the difference in the output distribution. Explain why scaling matters.  
3. **Attention visualization**: Using the `SimpleSelfAttention` class, feed a batch containing the sentence “I love deep learning” (embed each word with random vectors). Print the attention matrix for the first example and describe which words attend most to each other.  

Try these exercises to cement your understanding of self‑attention!