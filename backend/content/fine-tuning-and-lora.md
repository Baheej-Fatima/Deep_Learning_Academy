## Learning objectives
- Understand what **fine‑tuning** means for large language models (LLMs).  
- Grasp the idea behind **Low‑Rank Adaptation (LoRA)** and why it saves memory/computation.  
- See a concrete real‑world scenario where LoRA is useful.  
- Follow the basic math that describes LoRA.  
- Write and run a tiny PyTorch example that fine‑tunes a pretrained transformer with LoRA.  
- Recognize common pitfalls when applying LoRA.  

---

## Introduction
Large language models such as GPT‑3, LLaMA, or T5 are trained on billions of tokens.  
After this massive pre‑training, we often want the model to behave slightly differently for a specific task (e.g., answering questions about a company’s product line).  
The naïve way is to **re‑train all parameters** – costly in GPU memory and time.  

**Fine‑tuning** means updating only a small part of the network while keeping the rest fixed.  
**LoRA** (Low‑Rank Adaptation) is a clever fine‑tuning technique that adds tiny trainable matrices to each weight, leaving the original weights untouched. This gives the benefits of full fine‑tuning with a fraction of the resources.

---

## Detailed explanation
1. **Standard fine‑tuning**  
   - Load a pretrained model.  
   - Set `requires_grad=True` for *all* parameters.  
   - Run back‑propagation; every weight changes.  

2. **LoRA idea**  
   - For a weight matrix $W \in \mathbb{R}^{d_{\text{out}}\times d_{\text{in}}}$, keep $W$ frozen.  
   - Introduce two low‑rank matrices $A \in \mathbb{R}^{d_{\text{out}}\times r}$ and $B \in \mathbb{R}^{r\times d_{\text{in}}}$, where $r \ll \min(d_{\text{out}},d_{\text{in}})$.  
   - During the forward pass we use  
     $$\tilde{W}=W+\alpha \, A B,$$  
     where $\alpha$ is a scaling factor (often set to $1$).  
   - Only $A$ and $B$ are trained; $W$ stays constant.  

3. **Why low‑rank?**  
   - The product $AB$ has rank at most $r$, so it can only modify $W$ in a low‑dimensional subspace.  
   - This drastically reduces the number of trainable parameters: instead of $d_{\text{out}}d_{\text{in}}$, we train $r(d_{\text{out}}+d_{\text{in}})$.  

4. **Integration into transformers**  
   - LoRA is usually applied to the **query** and **value** projection matrices inside the self‑attention block.  
   - The rest of the model (layer norms, feed‑forward layers) can stay frozen.

---

## Real-life example
Imagine a **customer‑support chatbot** for a small online retailer.  
The retailer already has a powerful LLM that knows general English, but it does not know the retailer’s specific product catalog, return policy, or tone (“friendly, concise”).  

Instead of re‑training the whole model (which would require expensive GPUs), the engineering team adds LoRA adapters to the attention layers and trains them on a few hundred real support tickets.  
Result: the chatbot now answers with the correct product names and policy details while using only a few megabytes of extra parameters—perfect for deployment on a modest cloud VM.

---

## Math
For a single linear layer:

- Original computation: $y = W x + b$  
  - $W$: frozen weight matrix, size $d_{\text{out}}\times d_{\text{in}}$  
  - $b$: bias (optional)  

- LoRA‑augmented computation:  

  $$y = \bigl(W + \alpha A B\bigr) x + b$$  

  - $A$: trainable matrix $d_{\text{out}}\times r$  
  - $B$: trainable matrix $r\times d_{\text{in}}$  
  - $r$: chosen rank (e.g., $r=4$)  
  - $\alpha$: scaling factor (often $\alpha = 1$)  

During back‑propagation only $A$ and $B$ receive gradients, so the number of trainable parameters is  

$$\underbrace{r d_{\text{out}}}_{\text{A}} + \underbrace{r d_{\text{in}}}_{\text{B}} = r\,(d_{\text{out}}+d_{\text{in}}).$$  

If $d_{\text{out}}=d_{\text{in}}=2048$ and $r=4$, we train only $4\times(2048+2048)=16{,}384$ parameters instead of $2048^2\approx4.2$ M.

---

## Code
Below is a minimal PyTorch example that fine‑tunes a pretrained `distilbert-base-uncased` model on a dummy sentiment task using LoRA.  
We use the `peft` library (Parameter‑Efficient Fine‑Tuning) which implements LoRA for us.

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from peft import get_peft_model, LoraConfig, TaskType

# 1. Load a pretrained model and tokenizer
model_name = "distilbert-base-uncased"
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# 2. Define LoRA configuration
lora_cfg = LoraConfig(
    r=4,                # rank
    lora_alpha=32,      # scaling factor α
    target_modules=["classifier"],  # which weight(s) to adapt
    task_type=TaskType.SEQ_CLS
)

# 3. Wrap the model with LoRA adapters (adds A and B, freezes original weights)
model = get_peft_model(model, lora_cfg)

# 4. Dummy data: two sentences with labels 0/1
sentences = ["I love this product!", "Terrible experience."]
labels = torch.tensor([1, 0])

# 5. Tokenize
inputs = tokenizer(sentences, padding=True, return_tensors="pt")

# 6. Forward pass + loss
outputs = model(**inputs, labels=labels)
loss = outputs.loss
loss.backward()               # only LoRA params get gradients

# 7. Simple optimizer step
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
optimizer.step()
optimizer.zero_grad()

print("Training step completed. LoRA params updated.")
```

**Line‑by‑line explanation**

1. Import necessary libraries.  
2. Load a pretrained DistilBERT classifier (2‑class).  
3. Create a `LoraConfig` with rank `r=4` and scaling `α=32`. We tell LoRA to modify the final `classifier` layer.  
4. `get_peft_model` adds the low‑rank adapters and freezes all original weights.  
5-6. Prepare two example sentences and their sentiment labels, tokenize them, and compute the loss.  
7. Back‑propagation updates only the tiny LoRA matrices.  
8. Perform an optimizer step and reset gradients.

The script runs on CPU in a few seconds and demonstrates the whole pipeline.

---

## Common mistakes
| Mistake | Why it hurts | Fix |
|---------|--------------|-----|
| Setting `requires_grad=False` on the LoRA adapters | No parameters are updated, training does nothing. | Ensure `model.trainable_parameters()` includes the LoRA layers (the `peft` wrapper does this automatically). |
| Using a rank `r` that is too large (e.g., `r = 512`) | Memory/compute returns to full fine‑tuning, defeating the purpose. | Start with `r = 4` or `8`; increase only if validation performance plateaus. |
| Forgetting to scale the LoRA output (`lora_alpha`) | The adapter’s contribution may be too small, leading to slow convergence. | Use the default `lora_alpha = 32` or tune it together with learning rate. |
| Applying LoRA to every layer indiscriminately | Too many adapters can overfit on tiny datasets. | Target only the most impactful modules (usually attention Q/K/V or the final classifier). |
| Not resetting the optimizer after adding LoRA | Optimizer may still hold state for frozen parameters, wasting memory. | Re‑create the optimizer after wrapping the model. |

---

## Key takeaways
- Fine‑tuning adapts a pretrained LLM to a new task; LoRA does this with **tiny low‑rank matrices**.  
- Only the adapters (`A`, `B`) are trained; the massive original weights stay frozen.  
- Memory and compute drop from millions of parameters to a few thousand, enabling on‑device or cheap‑cloud training.  
- LoRA works best when applied to attention projections or the final classification head.  
- The technique is widely used in industry (e.g., customizing chatbots, domain‑specific assistants).  

---

## Practice
1. **Rank experiment**: Using the code above, change `r` from 2 to 16 and observe the number of trainable parameters (`model.print_trainable_parameters()`). Explain the trend.  
2. **Target module selection**: Modify `target_modules` to include `"distilbert.transformer.layer.0.attention.q_lin"` (the first query projection). Retrain for a few steps and compare loss to the baseline that only adapts the classifier. Which works better and why?  
3. **Scaling factor test**: Set `lora_alpha` to 1, 8, 64 while keeping `r=4`. Run one optimizer step each time and record the loss change. Summarize how the scaling factor influences learning speed.