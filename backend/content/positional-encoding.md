## Learning objectives
- Understand why neural networks need a notion of order for sequence data.  
- Explain the concept of positional encoding and how it injects position information.  
- Derive the sinusoidal formula used in the original Transformer.  
- Implement positional encoding in Python (NumPy/PyTorch).  
- Identify common pitfalls when using positional encodings.

## Introduction
When we feed a sentence like *“The cat sat”* to a model, the words are usually turned into vectors (embeddings).  
These vectors tell the model *what* each word means, but they say nothing about *where* the word appears in the sentence.  
In tasks such as translation or speech recognition, the order of tokens is crucial.  
Positional encoding (PE) is a simple trick that adds a unique “position tag” to each token embedding, letting the model distinguish “cat sat” from “sat cat”.

## Detailed explanation
Think of a sequence as a list of slots: slot 0, slot 1, slot 2, … .  
A positional encoding is a deterministic vector $p_i$ that depends only on the slot index $i$.  
We add $p_i$ to the token embedding $e_i$:

$$\tilde{e}_i = e_i + p_i$$  

The resulting vector $\tilde{e}_i$ now carries both *content* (the word) and *position* (the slot).  
Because the addition is element‑wise, the model can still use the same linear layers it would use for plain embeddings; the only extra information is the position.

Two main families exist:

1. **Learned PE** – treat positions as additional learnable parameters (like a lookup table).  
2. **Fixed (sinusoidal) PE** – compute $p_i$ with a deterministic function, typically sines and cosines of different frequencies. The original Transformer paper used the latter because it lets the model extrapolate to longer sequences than seen during training.

## Real-life example
Imagine a conveyor belt in a factory that assembles smartphones.  
Each station (slot) adds a component: screen, battery, camera, etc.  
If you only know *what* component is at a station but not *where* the station is, the robot can’t assemble the phone correctly.  
Positional encoding is like painting a unique color code on each station so the robot knows both the component type and its exact place on the belt.

## Math
The sinusoidal positional encoding for dimension $k$ (starting from $0$) is:

$$
p_i^{(k)} = 
\begin{cases}
\sin\!\left(\frac{i}{10000^{\frac{2k}{d}}}\right) & \text{if } k \text{ is even} \\
\cos\!\left(\frac{i}{10000^{\frac{2k+1}{d}}}\right) & \text{if } k \text{ is odd}
\end{cases}
$$

- $i$ – position index (0‑based).  
- $k$ – dimension index inside the encoding vector.  
- $d$ – total dimensionality of the encoding (must match the embedding size).  
- $10000$ – a constant that spreads frequencies across dimensions.

Why this works: even dimensions use sine, odd dimensions use cosine with the same frequency, giving each position a unique pattern that varies smoothly across positions. The different frequencies let the model easily learn relative distances (e.g., $p_{i+1} - p_i$).

## Code
Below is a minimal NumPy implementation and a quick sanity check.

```python
import numpy as np

def sinusoidal_pe(seq_len, d_model):
    """
    seq_len : length of the sequence (number of positions)
    d_model : dimensionality of each encoding vector
    """
    # Create a matrix of shape (seq_len, d_model) with position indices
    positions = np.arange(seq_len)[:, np.newaxis]          # (seq_len, 1)
    # Compute the denominator term 10000^{2k/d}
    div_term = np.exp(np.arange(0, d_model, 2) *
                      -(np.log(10000.0) / d_model))        # (d_model/2,)

    pe = np.zeros((seq_len, d_model))
    pe[:, 0::2] = np.sin(positions * div_term)            # even indices
    pe[:, 1::2] = np.cos(positions * div_term)            # odd indices
    return pe

# Example: 5 positions, 8‑dimensional encoding
pe_matrix = sinusoidal_pe(5, 8)
print(pe_matrix)
```

**Line‑by‑line explanation**

1. `import numpy as np` – load NumPy for array operations.  
2. `def sinusoidal_pe(...):` – define a function that returns a PE matrix.  
3. `positions = np.arange(seq_len)[:, np.newaxis]` – column vector `[0,1,…,seq_len‑1]`.  
4. `div_term = np.exp(np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))` – computes $10000^{-\frac{2k}{d}}$ for even $k$.  
5. `pe = np.zeros((seq_len, d_model))` – allocate the output matrix.  
6. `pe[:, 0::2] = np.sin(positions * div_term)` – fill even columns with sine values.  
7. `pe[:, 1::2] = np.cos(positions * div_term)` – fill odd columns with cosine values.  
8. Return the matrix; the print statement shows a concrete example.

## Common mistakes
| Mistake | Why it hurts | Fix |
|--------|--------------|-----|
| Using a different dimension for PE and token embeddings | Addition fails (shape mismatch) | Ensure `d_model` equals the embedding size. |
| Forgetting to scale the embeddings (e.g., $\sqrt{d}$) before adding PE (as done in the original Transformer) | Magnitude imbalance makes PE negligible | Multiply token embeddings by $\sqrt{d}$ or use layer‑norm after addition. |
| Applying learned PE but not initializing it (all zeros) | Model cannot differentiate positions early in training | Initialize with small random values or use the sinusoidal version as a warm‑start. |
| Truncating the PE matrix for longer sequences than seen during training (when using learned PE) | Model sees unseen positions → random behavior | Either use sinusoidal PE (which extrapolates) or pre‑allocate a large enough lookup table. |

## Key takeaways
- Positional encoding injects order information into otherwise order‑agnostic token embeddings.  
- The sinusoidal formulation provides a smooth, deterministic encoding that generalizes to longer sequences.  
- Implementation is a few lines of vectorized code; the main requirement is matching dimensions.  
- Common bugs revolve around shape mismatches and forgetting to balance magnitudes.

## Practice
1. **Shape check**: Write a function that takes a batch of token embeddings `(batch, seq_len, d_model)` and adds sinusoidal PE. Verify that the output shape is unchanged.  
2. **Relative distance**: Using the `sinusoidal_pe` function, compute the Euclidean distance between position vectors $p_{i}$ and $p_{i+3}$ for $i=0,\dots,4$ (with $d\_model=16$). Plot the distances – what pattern do you observe?  
3. **Learned vs. fixed**: Implement a learned positional embedding as a `torch.nn.Embedding` layer. Train a tiny Transformer on a synthetic copy‑task (input sequence = output sequence) using both learned and sinusoidal PE. Compare final training loss after 200 steps. Which converges faster?