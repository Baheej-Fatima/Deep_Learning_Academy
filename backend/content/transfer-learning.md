## Learning objectives
- Understand what **transfer learning** is and why it is useful in computer vision.  
- Identify the main components of a pre‑trained model (backbone, head).  
- Learn how to adapt a model trained on one dataset to a new, smaller dataset.  
- Be able to implement a simple transfer‑learning workflow in PyTorch (or Keras).  
- Recognize common pitfalls and how to avoid them.

## Introduction
Training a deep neural network from scratch often requires **thousands** of labeled images and many GPU hours. In many real‑world projects we only have a few hundred labeled examples. **Transfer learning** lets us reuse knowledge that a network has already learned on a large public dataset (e.g., ImageNet) and apply it to a new task. Think of it as borrowing the “visual vocabulary” of a model that already knows how to detect edges, textures, and object parts.

## Detailed explanation
1. **Pre‑trained backbone** – The early layers of a convolutional network learn generic features (edges, corners). These layers are called the *backbone* and are usually kept unchanged (frozen).  
2. **Task‑specific head** – The final layers (often a fully‑connected classifier) are specific to the original dataset. We replace them with a new head that matches the number of classes in our target problem.  
3. **Fine‑tuning** – After training the new head, we may unfreeze some deeper layers and continue training with a very low learning rate. This adjusts the generic features slightly to better fit the new domain.

The workflow can be visualized as:

```
[Input image] → [Frozen backbone] → [New head] → [Predictions]
```

## Real‑life example
Imagine a **retail store** that wants to automatically count how many customers are wearing masks in surveillance footage. They have only a few hundred annotated frames, but there exists a public model trained on millions of everyday images (ImageNet). By freezing the backbone of that model and adding a tiny classifier that distinguishes “mask” vs. “no mask”, the store can achieve high accuracy quickly, without collecting a massive dataset or training for days.

## Math
The loss we minimize is usually the **cross‑entropy** for classification:

$$
\mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N}\sum_{c=1}^{C} y_{i,c}\,\log\big(p_{i,c}\big)
$$

- $N$: number of training examples in the mini‑batch.  
- $C$: number of classes (e.g., 2 for mask / no‑mask).  
- $y_{i,c}$: ground‑truth indicator (1 if example $i$ belongs to class $c$, else 0).  
- $p_{i,c}$: predicted probability for class $c$ after the softmax layer.

During fine‑tuning we compute gradients only for the unfrozen parameters $\theta_{\text{train}}$:

$$
\theta_{\text{train}} \leftarrow \theta_{\text{train}} - \eta \,\nabla_{\theta_{\text{train}}}\mathcal{L}
$$

where $\eta$ is a small learning rate (e.g., $1\!\times\!10^{-4}$).

## Code
Below is a minimal PyTorch example that transfers a ResNet‑18 model to classify cats vs. dogs.

```python
import torch
import torch.nn as nn
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader

# 1. Load a pre‑trained ResNet‑18
model = models.resnet18(pretrained=True)

# 2. Freeze all backbone parameters
for param in model.parameters():
    param.requires_grad = False

# 3. Replace the final fully‑connected layer (originally 1000‑way)
num_features = model.fc.in_features          # size of the last hidden layer
model.fc = nn.Linear(num_features, 2)        # 2 classes: cat, dog

# 4. Define loss and optimizer (only the new head will be updated)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.fc.parameters(), lr=1e-3)

# 5. Simple data pipeline (assumes folder structure data/train/{cat,dog})
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])
train_dataset = datasets.ImageFolder('data/train', transform=transform)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# 6. Training loop (one epoch for brevity)
model.train()
for images, labels in train_loader:
    optimizer.zero_grad()               # clear previous gradients
    outputs = model(images)             # forward pass
    loss = criterion(outputs, labels)   # compute loss
    loss.backward()                     # back‑propagation
    optimizer.step()                    # update only fc weights
    print(f'Batch loss: {loss.item():.4f}')
```

**Line‑by‑line explanation**

1. Import required PyTorch modules.  
2. Load ResNet‑18 with ImageNet weights (`pretrained=True`).  
3. Freeze every parameter so gradients are not computed for them.  
4. Replace the original 1000‑class output layer with a new linear layer that outputs 2 scores.  
5. Create a loss function (`CrossEntropyLoss`) and an optimizer that only updates the new layer’s weights.  
6. Define a basic image transform (resize + tensor conversion).  
7. Load images from a folder where sub‑folders are class names (`ImageFolder`).  
8. Iterate over mini‑batches: zero gradients, forward pass, compute loss, back‑propagate, and step the optimizer.  

## Common mistakes
| Mistake | Why it hurts | Fix |
|---------|--------------|-----|
| Forgetting to set `requires_grad=False` for the backbone | All layers are updated → long training, possible over‑fitting on tiny data | Explicitly freeze before replacing the head. |
| Using a learning rate that is too high for fine‑tuning | Pre‑trained weights get destroyed quickly | Start with $10^{-3}$ for the head, $10^{-4}$ or lower when unfreezing deeper layers. |
| Mismatching input image size | Pre‑trained models expect a specific size (e.g., 224×224) | Resize or use the same transforms as the original training. |
| Not normalizing images with the same mean/std as ImageNet | Features become out of distribution | Apply `transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])`. |

## Key takeaways
- Transfer learning reuses generic visual features from a large source dataset, saving data and compute.  
- Freeze the backbone, replace the head, train the new head, then optionally fine‑tune deeper layers with a tiny learning rate.  
- Always match input preprocessing (size, normalization) to the pre‑trained model.  
- Small learning rates and careful unfreezing are crucial to avoid destroying useful knowledge.

## Practice
1. **Dataset swap** – Load a pre‑trained MobileNetV2 and adapt it to classify three types of fruit (apple, banana, orange) using a folder of 50 images per class. Report the validation accuracy after 5 epochs.  
2. **Partial unfreeze** – Starting from the ResNet‑18 example, unfreeze the last two residual blocks (`layer3` and `layer4`) and continue training for another 3 epochs. Observe how the loss changes compared to keeping everything frozen.  
3. **Normalization check** – Train the same cat/dog classifier twice: once with ImageNet normalization and once without. Plot the training loss curves and explain the difference.