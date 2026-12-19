## Learning objectives
- Understand why we need to save and load deep‑learning models.  
- Learn the two main ways to persist models: **state‑dict** (weights only) and **full model** (architecture + weights).  
- Be able to save a model to disk and later reload it for inference or further training.  
- Recognize common pitfalls (version mismatch, forgetting the optimizer state, etc.).  

## Introduction
When you finish training a neural network, the learned parameters (weights & biases) are the valuable part.  
If you shut down your notebook and lose those numbers, you have to start training again – a huge waste of time and compute.  
Saving a model writes those numbers (and optionally the model’s structure) to a file.  
Loading restores them so you can make predictions, continue training, or share the model with others.

## Detailed explanation
Deep‑learning libraries give two typical saving strategies:

| Strategy | What is stored | Typical file extension |
|----------|----------------|------------------------|
| **State‑dict** | Only the tensors that contain parameters (and optionally optimizer state) | `.pt` / `.pth` (PyTorch), `.ckpt` (TensorFlow) |
| **Full model** | Architecture *plus* parameters (the whole Python object) | `.h5` (Keras), `.pb` (TensorFlow) |

*Why two ways?*  
- **State‑dict** is lightweight, version‑portable, and lets you rebuild the model in a different script.  
- **Full model** is convenient for quick prototyping but can break if the code that defined the class changes.

The saving process is essentially:
1. **Choose a file path** (e.g., `model.pth`).  
2. **Call the library’s save function** with the object you want to persist.  
3. **(Optional) Save extra info** such as training epoch, loss history, or optimizer state.

Loading mirrors these steps:
1. **Re‑create the model architecture** (if using state‑dict).  
2. **Call the load function** to fill the model’s parameters.  
3. **Set the model to evaluation mode** (`model.eval()`) when you only need inference.

## Real‑life example
Imagine you are a data scientist at a retail company building a demand‑forecasting model.  
You train a LSTM network on last year’s sales data, which takes 4 hours on a GPU.  
At the end of the day you need to shut down the server for maintenance.  
If you have saved the model’s state‑dict, you can later spin up a new instance, load the weights, and immediately start predicting tomorrow’s demand or continue training with new data—no re‑training required.  
This is exactly how production pipelines keep models “alive” across days, weeks, or months.

## Math
Saving and loading do not involve new mathematics; they simply move the parameter tensors $W^{(l)}$ and bias vectors $b^{(l)}$ of each layer $l$ to and from storage.  
For completeness, a layer’s forward computation is  

$$
\mathbf{z}^{(l)} = W^{(l)}\mathbf{a}^{(l-1)} + b^{(l)},
\qquad
\mathbf{a}^{(l)} = \sigma\!\left(\mathbf{z}^{(l)}\right),
$$  

where $\sigma$ is the activation function.  
Saving preserves the values of $W^{(l)}$ and $b^{(l)}$ so the same $\mathbf{z}^{(l)}$ can be recomputed later.

## Code
Below is a minimal, runnable PyTorch example that demonstrates both saving strategies.  
```python
import torch
import torch.nn as nn

# 1️⃣ Define a tiny network
class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(10, 2)          # 10‑in, 2‑out linear layer

    def forward(self, x):
        return self.fc(x)

model = SimpleNet()                        # instantiate
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

# 2️⃣ Fake training step (just to change weights)
x_dummy = torch.randn(5, 10)               # 5 samples, 10 features each
y_dummy = torch.randn(5, 2)
criterion = nn.MSELoss()
loss = criterion(model(x_dummy), y_dummy)
loss.backward()
optimizer.step()

# 3️⃣ Save **state‑dict** (recommended)
torch.save({
    'model_state': model.state_dict(),
    'optimizer_state': optimizer.state_dict(),
    'epoch': 1
}, 'checkpoint.pth')

# 4️⃣ Load the checkpoint later
loaded_model = SimpleNet()                 # must create same architecture
loaded_opt = torch.optim.SGD(loaded_model.parameters(), lr=0.01)

checkpoint = torch.load('checkpoint.pth')
loaded_model.load_state_dict(checkpoint['model_state'])
loaded_opt.load_state_dict(checkpoint['optimizer_state'])
loaded_model.eval()                        # set to inference mode
print('Loaded model output:', loaded_model(x_dummy))
```
**Line‑by‑line explanation**

1. Import PyTorch modules.  
2. Define `SimpleNet` with one linear layer.  
3. Instantiate the model and an SGD optimizer.  
4‑7. Create dummy data, compute a loss, back‑propagate, and take one optimizer step – this changes the weights.  
9‑13. Call `torch.save` with a dictionary that holds the model’s `state_dict`, the optimizer’s `state_dict`, and the current epoch. The file `checkpoint.pth` now contains all necessary information.  
15‑18. To reload, recreate the same architecture (`SimpleNet`) and optimizer.  
19‑21. Load the dictionary from disk, copy the saved parameters into the new objects, and switch the model to evaluation mode (`eval`).  
22. Verify that the loaded model produces the same output as before saving.

## Common mistakes
| Mistake | Why it happens | Fix |
|---------|----------------|-----|
| Loading a state‑dict into a model with a different architecture | The keys in the dictionary no longer match | Ensure the class definition is identical or adjust the keys manually. |
| Forgetting to call `model.eval()` after loading | Layers like dropout or batch‑norm behave as during training, giving wrong predictions | Always set the model to evaluation mode when inference is needed. |
| Saving with one PyTorch version and loading with another that changes the serialization format | Incompatible binary format leads to `RuntimeError` | Keep library versions consistent, or use `torch.save(..., _use_new_zipfile_serialization=False)` for older formats. |
| Saving only the model but not the optimizer when you plan to continue training | Optimizer state (momentum, Adam’s moments) is lost, causing a sudden change in learning dynamics | Save both `model_state` and `optimizer_state` in the same checkpoint. |

## Key takeaways
- **Saving** preserves learned parameters; **loading** restores them.  
- Prefer **state‑dict** for flexibility and version safety.  
- Always recreate the architecture before loading a state‑dict.  
- Switch to `model.eval()` for inference; keep optimizer state if you will resume training.  

## Practice
1. **Exercise 1**: Train a small Keras `Sequential` model on the Iris dataset, save it with `model.save('iris.h5')`, then in a new notebook load it with `tf.keras.models.load_model` and evaluate on the test split.  
2. **Exercise 2**: Using the PyTorch code above, modify the checkpoint to also store a Python list `loss_history = [0.9, 0.7, 0.5]`. Load it back and print the list after restoring.  
3. **Exercise 3**: Simulate a version mismatch by saving a model with PyTorch 1.13, then install PyTorch 2.0 in a virtual environment and try to load the same file. Observe the error and write a short note on how you would avoid it in a real project.