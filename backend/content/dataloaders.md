## Learning objectives
- Understand why a **DataLoader** is needed when training deep learning models.  
- Learn the main components of a DataLoader: dataset, batching, shuffling, and parallel loading.  
- Be able to create a simple DataLoader with PyTorch (or Keras) and iterate over it.  
- Recognize common pitfalls and how to avoid them.

## Introduction
When you train a neural network you rarely feed the whole training set to the model at once.  
Instead you split the data into **mini‑batches**, shuffle the order each epoch, and load the
samples efficiently from disk or memory.  
A **DataLoader** is a utility that automates all of these steps so you can focus on the
model itself.

## Detailed explanation
1. **Dataset** – an object that knows how to return a single sample (input + label) given an index.  
2. **Batching** – groups a fixed number of samples (batch size *B*) into a single tensor.  
3. **Shuffling** – randomises the order of indices each epoch to break unwanted patterns.  
4. **Parallel loading** – uses multiple worker processes/threads to read data while the GPU
   is busy training, reducing idle time.

The DataLoader therefore performs the loop:

```
for epoch in range(num_epochs):
    for batch in DataLoader(dataset, batch_size=B, shuffle=True, num_workers=W):
        train_step(batch)
```

## Real‑life example
Imagine you run an online clothing store and want to train a model that predicts the
size a customer will buy based on a photo of the garment.  
Your image files are stored on a server. Loading each image one‑by‑one while the
GPU waits would be as slow as a cashier checking every item manually.  
A DataLoader acts like a team of assistants: while the GPU processes batch 1,
assistant 2 reads batch 2 from disk, assistant 3 prepares batch 3, and so on.
The result is a smooth, fast checkout line (training loop) with no idle time.

## Math
The only math needed is the definition of a mini‑batch average loss:

$$
\mathcal{L}_{\text{batch}} = \frac{1}{B}\sum_{i=1}^{B} \ell\big(f(x_i; \theta), y_i\big)
$$

- $B$ – batch size.  
- $x_i$ – input sample $i$ in the batch.  
- $y_i$ – corresponding label.  
- $f(\cdot;\theta)$ – neural network with parameters $\theta$.  
- $\ell(\cdot,\cdot)$ – loss function (e.g., cross‑entropy).  

The DataLoader simply supplies the set $\{(x_i, y_i)\}_{i=1}^{B}$ for each step.

## Code
Below is a minimal, runnable PyTorch example that creates a synthetic dataset,
wraps it in a DataLoader, and prints the shape of each batch.

```python
import torch
from torch.utils.data import Dataset, DataLoader

# 1️⃣ Define a tiny dataset -------------------------------------------------
class MyDataset(Dataset):
    """Returns a random 10‑dim vector and a binary label."""
    def __init__(self, length=1000):
        self.length = length                     # total number of samples

    def __len__(self):
        return self.length                       # required by DataLoader

    def __getitem__(self, idx):
        # idx is ignored; we generate data on the fly
        x = torch.randn(10)                      # random input tensor
        y = torch.randint(0, 2, (1,)).float()    # random 0/1 label
        return x, y

# 2️⃣ Create the DataLoader -------------------------------------------------
dataset = MyDataset()
loader = DataLoader(
    dataset,
    batch_size=32,          # 32 samples per batch
    shuffle=True,          # random order each epoch
    num_workers=2,         # two subprocesses load data in parallel
)

# 3️⃣ Iterate over one epoch -------------------------------------------------
for batch_idx, (inputs, targets) in enumerate(loader):
    print(f'Batch {batch_idx}: inputs shape {inputs.shape}, targets shape {targets.shape}')
    # Here you would call optimizer.zero_grad(), loss.backward(), optimizer.step()
    # For demonstration we stop after the first two batches
    if batch_idx == 1:
        break
```

**Line‑by‑line explanation**

1. Import PyTorch utilities.  
2. Subclass `Dataset` and implement `__len__` (size) and `__getitem__` (return a sample).  
3. In `__getitem__` we create a random 10‑dim feature vector `x` and a random binary label `y`.  
4. Instantiate the dataset with 1 000 samples.  
5. Build a `DataLoader` with batch size 32, shuffling, and two worker processes.  
6. Loop over the loader: each iteration yields a tuple `(inputs, targets)` where
   `inputs` has shape `[32, 10]` and `targets` has shape `[32, 1]`.  
7. We print the shapes and stop after two batches to keep the demo short.

## Common mistakes
| Mistake | Why it hurts | Fix |
|---------|--------------|-----|
| Forgetting `shuffle=True` for training data | Model sees the same order each epoch → slower convergence | Set `shuffle=True` (keep `shuffle=False` for validation). |
| Using a batch size that does not fit GPU memory | Out‑of‑memory crashes | Reduce `batch_size` or use gradient accumulation. |
| Setting `num_workers=0` on a large dataset | Data loading becomes a bottleneck | Increase `num_workers` (usually 2‑4 per GPU). |
| Returning mutable objects from `__getitem__` | Unexpected side‑effects when workers share memory | Return fresh tensors (as in the example). |

## Key takeaways
- A DataLoader bridges the gap between raw data storage and the training loop.  
- It handles batching, shuffling, and parallel loading automatically.  
- Proper batch size, shuffling, and number of workers are the three knobs you tune for speed and performance.  

## Practice
1. **Change the dataset**: Modify `MyDataset` to load real images from a folder using `torchvision.io.read_image`. Verify that the DataLoader still works.  
2. **Experiment with workers**: Run the provided script with `num_workers` = 0, 1, 4 and record the time taken to load the first 100 batches. Explain the observed trend.  
3. **Custom collate function**: Write a collate function that pads variable‑length sequences (e.g., lists of different lengths) to the same length within a batch, and pass it to `DataLoader` via the `collate_fn` argument. Test it on a tiny list‑of‑lists dataset.