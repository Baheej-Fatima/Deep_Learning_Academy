## Learning objectives
- Understand the high‑level building blocks of modern Large Language Models (LLMs).  
- Grasp how tokenisation, embeddings, transformer layers, and output heads work together.  
- See a concrete everyday use‑case that illustrates the architecture.  
- Follow a simple Python implementation of a tiny transformer‑style model.  
- Identify common pitfalls when building or fine‑tuning LLMs.  

---

## Introduction
Large Language Models such as GPT‑4, LLaMA, or Claude can read a prompt and generate fluent text.  
Despite their impressive capabilities, the core architecture is surprisingly uniform: **the transformer**.  
In this lesson we will break down the transformer into digestible pieces, starting from raw text and ending with the next‑token prediction.

---

## Detailed explanation
1. **Tokenisation** – Raw characters are split into *tokens* (usually sub‑word units).  
   Example: “playing” → `["play", "##ing"]`.  
   Tokens are mapped to integer IDs using a vocabulary.

2. **Embedding layer** – Each token ID is turned into a dense vector:  
   $$\mathbf{e}_i = \mathbf{W}_{\text{emb}} \cdot \mathbf{one\_hot}(i)$$  
   where $\mathbf{W}_{\text{emb}} \in \mathbb{R}^{V \times d}$, $V$ = vocab size, $d$ = embedding dimension.

3. **Positional encoding** – Since the transformer has no recurrence, we add a vector that tells the model *where* each token sits in the sequence. A common choice is sinusoidal encoding:  
   $$\text{PE}_{(pos,2k)} = \sin\left(\frac{pos}{10000^{2k/d}}\right),\quad
     \text{PE}_{(pos,2k+1)} = \cos\left(\frac{pos}{10000^{2k/d}}\right)$$  
   This is added to the token embeddings.

4. **Transformer blocks** – Each block contains two sub‑layers:  
   - **Multi‑Head Self‑Attention (MHSA)**: lets every token attend to every other token. For a single head:  
     $$\text{Attention}(Q,K,V)=\text{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V$$  
     where $Q = XW_Q$, $K = XW_K$, $V = XW_V$, and $d_k$ is the head dimension.  
   - **Feed‑Forward Network (FFN)**: a position‑wise MLP, usually $ \text{FFN}(x)=\text{GELU}(xW_1 + b_1)W_2 + b_2$.

   Residual connections and layer normalisation wrap each sub‑layer:
   $$\text{Output}= \text{LayerNorm}(x + \text{SubLayer}(x))$$

5. **Stacking** – An LLM stacks many identical transformer blocks (e.g., 96 layers) to increase depth.

6. **Output head** – The final hidden state for the last token is projected back to vocab size:  
   $$\mathbf{logits}= \mathbf{h}_\text{last} \mathbf{W}_{\text{out}} + \mathbf{b}_{\text{out}}$$  
   Applying softmax yields a probability distribution over the next token.

---

## Real-life example
Imagine a **customer‑service chatbot** for an online retailer.  
A user types “I need a size ___ for the blue jacket.”  
1. The text is tokenised (`["I", "need", "a", "size", "..."]`).  
2. Each token becomes an embedding, enriched with its position in the sentence.  
3. The transformer layers let the word “size” attend to “blue jacket”, learning that the missing word is likely a size label (e.g., “M”, “L”).  
4. The output head predicts the most probable token (“M”) and the chatbot replies “I need a size **M** for the blue jacket.”  

The same architecture powers more complex tasks like drafting emails or writing code, simply by training on larger, more diverse text corpora.

---

## Math
The core formula for a single attention head is:
$$
\text{Attention}(Q,K,V)=\text{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V
$$
- $Q$, $K$, $V$: query, key, value matrices derived from the same input $X$.  
- $d_k$: dimensionality of each head (helps keep gradients stable).  
- $\text{softmax}$ turns the scaled dot‑product scores into a probability distribution that weights the values $V$.

The multi‑head version concatenates the results of $h$ heads and linearly projects them back:
$$
\text{MHSA}(X)=\text{Concat}(\text{head}_1,\dots,\text{head}_h)W_O
$$

---

## Code
Below is a **tiny transformer** built with PyTorch that predicts the next character in a toy alphabet. It is fully runnable.

```python
import torch
import torch.nn as nn

# 1. Hyper‑parameters
vocab_size = 27          # 26 letters + space
embed_dim = 32
num_heads = 2
num_layers = 2
seq_len = 10

# 2. Simple transformer model
class MiniTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim,
                                                   nhead=num_heads,
                                                   dim_feedforward=64,
                                                   activation='gelu')
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc_out = nn.Linear(embed_dim, vocab_size)

    def forward(self, x):
        # x: (batch, seq_len) token IDs
        x = self.token_emb(x) + self.pos_emb[:, :x.size(1), :]   # add positional info
        x = x.permute(1, 0, 2)          # transformer expects (seq, batch, dim)
        x = self.transformer(x)        # (seq, batch, dim)
        x = x[-1]                       # take hidden state of last token
        logits = self.fc_out(x)        # (batch, vocab)
        return logits

# 3. Dummy data (batch of 2 sequences)
batch = torch.randint(0, vocab_size, (2, seq_len))
model = MiniTransformer()
logits = model(batch)               # shape (2, vocab_size)
print(logits.shape)                # -> torch.Size([2, 27])
```

**Line‑by‑line explanation**

1. Import PyTorch modules.  
2. Define model size: vocabulary, embedding dimension, heads, layers, and maximum sequence length.  
3. `MiniTransformer` class creates:
   - `token_emb`: learns a vector for each token ID.  
   - `pos_emb`: a learnable positional embedding (added to token embeddings).  
   - `nn.TransformerEncoderLayer`: one transformer block (self‑attention + FFN).  
   - `nn.TransformerEncoder`: stacks `num_layers` of the block.  
   - `fc_out`: final linear layer mapping hidden state to vocab logits.  
4. In `forward`, we embed tokens, add positions, reshape for the transformer, run the encoder, pick the last token’s hidden state, and compute logits.  
5. Create a random batch of token IDs, instantiate the model, and obtain logits.  

---

## Common mistakes
| Mistake | Why it hurts | Fix |
|---------|--------------|-----|
| Forgetting positional encoding | Model treats all tokens as a bag, losing order information. | Add sinusoidal or learnable position vectors. |
| Using too large a learning rate | Can cause divergence, especially with the softmax in attention. | Start with $1e^{-4}$–$5e^{-4}$ and use warm‑up. |
| Not masking future tokens during training | Model sees the answer it should predict, leading to data leakage. | Apply a causal mask in the attention matrix. |
| Mixing up dimensions (seq vs batch) | PyTorch’s transformer expects `(seq, batch, dim)`. | Use `.permute` as shown in the code. |

---

## Key takeaways
- An LLM is a stack of transformer blocks that repeatedly apply self‑attention and feed‑forward layers.  
- Tokenisation → embeddings → positional encoding → transformer → output head is the full pipeline.  
- Self‑attention lets each token gather information from the whole context, which is why LLMs excel at language understanding.  
- Implementing a tiny version helps demystify the architecture and reveals common pitfalls early.

---

## Practice
1. **Tokenisation exercise**: Using the `sentencepiece` library, train a sub‑word tokenizer on a small text file (e.g., a few paragraphs) and list the first 10 token‑ID pairs.  
2. **Masking test**: Modify the code above to add a causal mask so that each position can only attend to earlier positions. Verify that the attention matrix is lower‑triangular.  
3. **Scaling experiment**: Increase `num_layers` to 4 and `embed_dim` to 64, then train the model on a synthetic dataset (e.g., next‑character prediction on “hello world”). Observe how loss changes with depth.