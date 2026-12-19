## Learning objectives
- Understand what “attention” means in deep learning and why it is useful.  
- Describe the three main steps of a basic attention mechanism (score, weighting, aggregation).  
- Follow the simple math behind scaled dot‑product attention.  
- Implement a tiny attention layer in PyTorch and see it work on dummy data.  
- Identify common pitfalls when using attention.

## Introduction
When a model processes a sequence (words in a sentence, frames in a video, sensor readings over time), not every element is equally important for the current decision. **Attention** lets the model learn to focus on the most relevant parts, much like how you read a paragraph and pay extra attention to the words that matter for the meaning.

The breakthrough came with the *Transformer* architecture (Vaswani et al., 2017), which replaced recurrent networks with pure attention. Since then, attention appears in language models, vision transformers, speech recognizers, and even recommendation systems.

## Detailed explanation
A vanilla attention module works in three steps:

1. **Score** – For a *query* vector \(q\) (what we are looking for) and a set of *key* vectors \(\{k_i\}\) (representations of each element), compute a similarity score \(s_i\).  
2. **Weight** – Convert scores into probabilities \(\alpha_i\) with a softmax, so they sum to 1.  
3. **Aggregate** – Multiply each *value* vector \(v_i\) (the information we may want to retrieve) by its weight \(\alpha_i\) and sum them: the result is the *attention output*.

The model learns the queries, keys, and values (usually linear projections of the same input). Because the weights are data‑dependent, the network can dynamically decide where to look.

## Real‑life example
Imagine a customer‑service chatbot that must answer: *“I bought a laptop last week, but the battery drains fast.”*  
- The **query** is the current user utterance.  
- The **keys** are embeddings of all previous messages in the conversation.  
- The **attention scores** tell the model which earlier messages (e.g., “I bought a laptop last week”) are most relevant.  
- The **values** carry the actual content of those messages, and the weighted sum produces a context vector that helps the bot generate a precise reply about battery issues.

Thus, attention mimics a human reading the conversation and focusing on the parts that matter.

## Math
The most common form is **scaled dot‑product attention**:

\[
\begin{aligned}
\text{Score}_{i} &= \frac{q \cdot k_i}{\sqrt{d_k}} \\
\alpha_i &= \frac{\exp(\text{Score}_{i})}{\sum_{j}\exp(\text{Score}_{j})} \\
\text{Attention}(q, K, V) &= \sum_{i}\alpha_i \, v_i
\end{aligned}
\]

- \(q \in \mathbb{R}^{d_k}\) – query vector.  
- \(k_i \in \mathbb{R}^{d_k}\) – i‑th key vector.  
- \(v_i \in \mathbb{R}^{d_v}\) – i‑th value vector.  
- \(d_k\) – dimensionality of keys/queries; the division by \(\sqrt{d_k}\) prevents large dot products from pushing the softmax into saturated regions.

## Code
Below is a minimal PyTorch implementation of single‑head attention on a batch of 2 sequences, each of length 3, with embedding size 4.

```python
import torch
import torch.nn.functional as F

# Dummy input: (batch, seq_len, embed_dim)
x = torch.arange(24, dtype=torch.float32).view(2, 3, 4)

# Linear projections to queries, keys, values
W_q = torch.nn.Linear(4, 4, bias=False)
W_k = torch.nn.Linear(4, 4, bias=False)
W_v = torch.nn.Linear(4, 4, bias=False)

q = W_q(x)          # (2, 3, 4)
k = W_k(x)          # (2, 3, 4)
v = W_v(x)          # (2, 3, 4)

# Compute scaled dot‑product attention
# 1) scores: (batch, seq_len, seq_len)
scores = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(torch.tensor(4.0))
# 2) softmax over the last dimension (the keys)
weights = F.softmax(scores, dim=-1)
# 3) weighted sum of values
attn_output = torch.matmul(weights, v)   # (2, 3, 4)

print("Attention weights:", weights)
print("Output shape:", attn_output.shape)
```

**Line‑by‑line explanation**
1. Create a dummy tensor `x` with shape `(batch, seq_len, embed_dim)`.  
2. Define three linear layers that map the embedding to queries, keys, and values.  
3. Apply the layers to obtain `q`, `k`, `v`.  
4. Compute the dot product between each query and all keys, then scale by \(\sqrt{d_k}=2\).  
5. Apply softmax so each row of `weights` sums to 1.  
6. Multiply the weights by the value matrix to get the final attended representation.

The code runs in a few milliseconds and prints the attention distribution for each token.

## Common mistakes
| Mistake | Why it hurts | Fix |
|---------|--------------|-----|
| Forgetting the \(\sqrt{d_k}\) scaling | Softmax becomes too sharp → gradients vanish | Divide scores by `torch.sqrt(d_k)` |
| Using the same linear layer for queries and keys | Reduces expressive power | Create separate `W_q` and `W_k` |
| Applying softmax over the wrong axis | Weights no longer correspond to keys | Use `dim=-1` (keys dimension) |
| Not masking padding tokens in NLP | Model attends to meaningless positions | Add a large negative mask before softmax |

## Key takeaways
- Attention lets a model **learn where to look** in a sequence, producing a weighted summary of relevant information.  
- Scaled dot‑product attention is simple: compute similarity, softmax, then weighted sum.  
- The mechanism is fully differentiable, so the network learns queries, keys, and values end‑to‑end.  
- Proper scaling, masking, and separate projections are essential for stable training.

## Practice
1. **Manual computation**: Given queries `q = [1,0]`, keys `k1 = [1,1]`, `k2 = [0,1]`, values `v1 = [2,0]`, `v2 = [0,2]`, compute the attention output by hand (use \(d_k=2\)).  
2. **Masking**: Extend the provided PyTorch code to mask out the second token in each sequence (pretend it is padding). Verify that its attention weight becomes (near) zero.  
3. **Multi‑head intuition**: Explain in a few sentences why using several attention heads (each with its own projections) can capture richer relationships than a single head.