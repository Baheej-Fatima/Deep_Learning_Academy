## Learning objectives
- Understand why we need to evaluate Large Language Models (LLMs).  
- Identify the main categories of evaluation metrics.  
- Learn how to compute a simple metric (perplexity) and a human‑centred metric (BLEU).  
- Be able to run a basic evaluation script in Python.  
- Recognize common pitfalls when interpreting results.

## Introduction
When you train a huge language model, you must answer the question: *Is it any good?*  
Evaluation tells us whether the model generates useful, accurate, and safe text.  
Just like a teacher grades an essay, we give LLMs scores that guide research, product decisions, and safety checks.

## Detailed explanation
Evaluation methods fall into three buckets:

| Category | What it measures | Typical metric |
|----------|------------------|----------------|
| **Intrinsic** | How well the model predicts language data, independent of any downstream task. | Perplexity, Cross‑entropy |
| **Extrinsic** | How the model helps solve a real task (e.g., translation, summarisation). | Accuracy, F1, ROUGE |
| **Human‑centred** | How people perceive the output (fluency, relevance, safety). | BLEU, GPT‑Eval, human rating scales |

*Intrinsic* metrics are cheap: they only need a test corpus and the model’s probability distribution.  
*Extrinsic* metrics need a downstream pipeline (e.g., feed the model’s summary to a classifier).  
*Human‑centred* metrics need people to read and rate the text, which is expensive but often the most trustworthy.

### Perplexity (intrinsic)
Perplexity measures how “surprised” a model is by a reference text.  
If the model assigns probability $p(w_i)$ to each token $w_i$ in a sequence of length $N$, the average negative log‑likelihood is  

$$
\text{NLL} = -\frac{1}{N}\sum_{i=1}^{N}\log p(w_i)
$$  

Perplexity is the exponential of NLL:

$$
\text{Perplexity} = e^{\text{NLL}} = \exp\!\left(-\frac{1}{N}\sum_{i=1}^{N}\log p(w_i)\right)
$$  

Lower perplexity → better predictive ability.

### BLEU (human‑centred)
BLEU compares n‑gram overlap between a model’s output and one or more reference texts.

$$
\text{BLEU} = BP \times \exp\!\Bigg(\sum_{n=1}^{N} w_n \log p_n\Bigg)
$$  

- $p_n$ = precision of n‑grams (fraction of model n‑grams that appear in references).  
- $w_n$ = weight (commonly $w_n = \frac{1}{N}$).  
- $BP$ = brevity penalty, penalising overly short outputs.

BLEU is not perfect, but it gives a quick, reproducible score for tasks like translation.

## Real-life example
Imagine a **customer‑support chatbot** for an e‑commerce site.  
You train an LLM to answer questions like “Where is my order?”  

1. **Intrinsic check**: Compute perplexity on a held‑out set of past chat logs. A high perplexity suggests the model struggles with the domain’s vocabulary.  
2. **Extrinsic check**: Deploy the model on a test set of real queries, then measure **accuracy** of the extracted order status (e.g., compare to the ground‑truth database).  
3. **Human‑centred check**: Ask real customers to rate the replies on a 1‑5 scale for *helpfulness* and *politeness*.  

If perplexity is low but human ratings are poor, the model may be fluent but not aligned with business goals.  

## Math
No heavy math for this topic beyond the formulas above. All symbols have been defined.

## Code
Below is a minimal PyTorch example that computes perplexity on a test set.

```python
import torch
from torch.nn.functional import cross_entropy
from transformers import GPT2Tokenizer, GPT2LMHeadModel

# 1️⃣ Load a small pretrained model and its tokenizer
tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
model = GPT2LMHeadModel.from_pretrained('gpt2')
model.eval()                     # set to inference mode

# 2️⃣ Example test sentences
sentences = [
    "The quick brown fox jumps over the lazy dog.",
    "Artificial intelligence is transforming many industries."
]

# 3️⃣ Tokenize and create input ids
inputs = tokenizer(sentences, return_tensors='pt', padding=True)

# 4️⃣ Compute log‑likelihood for each token
with torch.no_grad():
    outputs = model(**inputs, labels=inputs['input_ids'])
    # cross_entropy returns the average loss per token (negative log‑likelihood)
    nll = outputs.loss.item()          # scalar NLL

# 5️⃣ Convert NLL to perplexity
perplexity = torch.exp(torch.tensor(nll)).item()
print(f'Perplexity: {perplexity:.2f}')
```

**Line‑by‑line explanation**

1. Import PyTorch and the Hugging Face `transformers` library.  
2. Load a pre‑trained GPT‑2 model and its tokenizer.  
3. Define two short test sentences (our “held‑out” data).  
4. Tokenize the sentences, padding them to the same length; `input_ids` are the token numbers the model understands.  
5. Run the model in a `torch.no_grad()` block (no gradients needed for evaluation).  
   - By passing `labels=inputs['input_ids']`, the model computes the cross‑entropy loss internally, which equals the average negative log‑likelihood per token.  
6. Convert the loss to perplexity using the exponential function and print it.

## Common mistakes
| Mistake | Why it’s wrong | Fix |
|---------|----------------|-----|
| Using training data for perplexity | Gives an overly optimistic score (model has seen the data). | Always evaluate on a **held‑out** test set. |
| Ignoring the brevity penalty in BLEU | Short, generic replies get high n‑gram precision but are useless. | Compute the full BLEU formula or use libraries that include `BP`. |
| Treating a single metric as the final verdict | Different metrics capture different aspects; a low perplexity does not guarantee safe answers. | Combine intrinsic, extrinsic, and human‑centred evaluations. |
| Forgetting to set the model to `eval()` mode | Dropout or batch‑norm behave differently, inflating loss. | Call `model.eval()` before inference. |

## Key takeaways
- **Evaluation is multi‑dimensional**: intrinsic (perplexity), extrinsic (task accuracy), and human‑centred (BLEU, ratings).  
- **Perplexity** is easy to compute and tells you how well the model predicts language.  
- **BLEU** measures surface similarity to references; useful for translation or summarisation but not a complete quality gauge.  
- Always use **unseen data** and combine several metrics before deciding a model is “good”.  

## Practice
1. **Compute perplexity**: Using the code above, replace the two sentences with a list of 5‑10 sentences from a news article and report the perplexity.  
2. **BLEU calculation**: Install `nltk` (`pip install nltk`) and write a short script that computes BLEU between the model’s generated summary and a human‑written reference.  
3. **Human rating simulation**: Create a list of 5 model replies to customer questions. Ask a friend to rate each reply on a 1‑5 scale for *helpfulness*. Compute the average rating and discuss how it compares to the perplexity you obtained in exercise 1.