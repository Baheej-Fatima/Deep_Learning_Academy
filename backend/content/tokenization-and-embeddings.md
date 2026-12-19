## Learning objectives
- Understand what **tokenization** is and why it is needed for language models.  
- Grasp the concept of **embeddings** and how they turn tokens into vectors.  
- See the connection between tokens, embeddings, and modern LLMs.  
- Be able to implement a simple tokenizer and embedding lookup in Python.  

## Introduction
When a computer reads text, it cannot work with raw characters like we do.  
It needs the text broken into **tokens** – the smallest meaningful pieces (words, sub‑words, or characters).  
After tokenization, each token is mapped to a numeric vector called an **embedding**.  
These vectors are the language model’s “language of thought”: they capture meaning, syntax, and relationships in a form the model can process.

## Detailed explanation
1. **Tokenization**  
   - **Word tokenization**: split on spaces (`"I love AI"` → `["I","love","AI"]`).  
   - **Sub‑word tokenization** (e.g., BPE, WordPiece): break rare words into common pieces (`"unbelievable"` → `["un", "##believ", "##able"]`).  
   - **Why sub‑words?** They keep the vocabulary size manageable while still representing any word.

2. **Vocabulary**  
   - A fixed list of all tokens the model knows, each assigned an integer ID.  
   - Example: `{"I":0, "love":1, "AI":2, "<unk>":3}`.

3. **Embeddings**  
   - For each token ID we store a dense vector **e** ∈ ℝᵈ (d = embedding dimension).  
   - The embedding matrix **E** has shape *(|V|, d)*, where |V| is vocab size.  
   - Looking up a token is a simple row‑selection: if token ID = i, its embedding = **E**[i].

4. **From tokens to model input**  
   - Text → token IDs → embedding vectors → transformer layers → output probabilities.

## Real‑life example
Imagine a **customer‑support chatbot** for an e‑commerce site.  
A user writes: “I want to return my order #12345”.  
1. The tokenizer splits the sentence into tokens, handling the special token “#12345” as a sub‑word piece.  
2. Each token is turned into an embedding.  
3. The embeddings capture that “return” is related to “refund”, “order” is a purchase, and the number is an identifier.  
4. The model uses these vectors to decide the appropriate response (“Sure, I can help you with a return”).  
Without tokenization and embeddings, the model would see a meaningless string of characters and could not generalize.

## Math
The embedding lookup can be written as a matrix multiplication with a one‑hot vector:

$$
\mathbf{e}_i = \mathbf{E}^\top \mathbf{h}_i,
$$

where  

- $\mathbf{E} \in \mathbb{R}^{|V| \times d}$ is the embedding matrix,  
- $\mathbf{h}_i \in \{0,1\}^{|V|}$ is a one‑hot vector with a 1 at position $i$ (the token ID),  
- $\mathbf{e}_i \in \mathbb{R}^{d}$ is the resulting embedding.

Because $\mathbf{h}_i$ has only one non‑zero entry, this multiplication simply selects row $i$ of **E**.

## Code
```python
import torch          # PyTorch provides tensors and an easy embedding layer

# 1️⃣ Define a tiny vocabulary and token‑to‑id map
vocab = {"I": 0, "love": 1, "AI": 2, "<unk>": 3}
token_ids = [vocab.get(tok, vocab["<unk>"]) for tok in ["I", "love", "AI"]]

# 2️⃣ Create an embedding layer: |V|=4 tokens, d=5 dimensions
embedding = torch.nn.Embedding(num_embeddings=len(vocab), embedding_dim=5)

# 3️⃣ Convert list of IDs to a tensor (shape: [seq_len])
ids_tensor = torch.tensor(token_ids, dtype=torch.long)

# 4️⃣ Look up embeddings – result shape: [seq_len, d]
embeds = embedding(ids_tensor)

print("Token IDs :", token_ids)
print("Embeddings:\n", embeds)
```
**Line‑by‑line explanation**

1. Import PyTorch.  
2. Build a small vocab and map each word to an integer; unknown words go to `<unk>`.  
3. Convert the sentence “I love AI” into a list of IDs.  
4. `nn.Embedding` creates a learnable matrix **E** of size 4 × 5 (4 tokens, 5‑dim vectors).  
5. Turn the ID list into a tensor so PyTorch can index it.  
6. Call the embedding layer; it returns the 5‑dim vector for each token.  
7. Print results to see the numeric vectors.

## Common mistakes
| Mistake | Why it happens | How to fix it |
|---------|----------------|---------------|
| Using a **character tokenizer** for a model trained on sub‑words. | Vocabulary mismatch → many unknown tokens. | Use the same tokenizer (BPE/WordPiece) that the model was trained with. |
| Forgetting to add **special tokens** (`<bos>`, `<eos>`, `<pad>`). | Model expects them for sequence boundaries or batching. | Insert them according to the model’s documentation. |
| Treating embeddings as **static** after training. | Fine‑tuning often updates embeddings for the new task. | Allow `requires_grad=True` if you want them to adapt. |
| Mixing **different vocab sizes** when loading a pre‑trained embedding matrix. | Index out‑of‑range errors. | Ensure the vocab you use matches the embedding matrix exactly. |

## Key takeaways
- Tokenization converts raw text into a sequence of discrete IDs.  
- An embedding matrix maps each ID to a dense vector that the model can process.  
- Sub‑word tokenizers balance vocabulary size and coverage, crucial for modern LLMs.  
- The lookup operation is mathematically a row selection from the embedding matrix.  

## Practice
1. **Tokenize** the sentence “Machine learning is fun!” using the provided `vocab = {"Machine":0, "learning":1, "is":2, "fun":3, "!":4, "<unk>":5}` and list the resulting token IDs.  
2. Write a PyTorch snippet that creates an embedding layer with `num_embeddings=6` and `embedding_dim=3`, then obtains the embedding for token ID `2`. Print the shape of the output.  
3. Explain in one sentence why sub‑word tokenization helps LLMs handle rare or misspelled words.