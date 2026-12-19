## Learning objectives
- Understand what image segmentation is and why it matters.  
- Distinguish between **semantic** and **instance** segmentation.  
- Learn the basic pipeline of a segmentation model (pre‑processing → model → post‑processing).  
- See a concrete real‑world use case.  
- Grasp the simple loss function used for binary segmentation.  
- Implement a tiny segmentation network in PyTorch and run it on a synthetic image.  
- Recognise common pitfalls and how to avoid them.  

---

## Introduction
When a computer looks at a picture, it usually sees a grid of pixel values. **Classification** tells the computer *what* is in the whole image (e.g., “cat”). **Segmentation** goes a step further: it tells the computer *where* each object or region is by assigning a label to **every pixel**. The output is often called a **mask** – a black‑and‑white (or multi‑color) image where each color corresponds to a class.

---

## Detailed explanation
1. **Input image** – a tensor of shape `(C, H, W)` (channels, height, width).  
2. **Feature extractor** – usually a convolutional neural network (CNN) that learns spatial patterns.  
3. **Upsampling / decoder** – restores the spatial resolution lost during down‑sampling so we can predict a label for each original pixel.  
4. **Output mask** – same height and width as the input; each pixel holds a class probability (softmax) or a binary value (sigmoid).  

Two main types:  

- **Semantic segmentation** – all pixels of the same class share the same label (e.g., all road pixels = “road”).  
- **Instance segmentation** – separates different objects of the same class (e.g., two separate cars).  

For beginners we focus on **binary semantic segmentation** (foreground vs. background).

---

## Real‑life example
**Agricultural drone monitoring** – A drone flies over a field and captures images. Farmers want to know exactly which pixels belong to crops and which belong to weeds. By segmenting the image, the software produces a mask that highlights weed regions. The farmer can then spray herbicide only where weeds are present, saving chemicals and protecting the crops. This everyday scenario shows how pixel‑level decisions can lead to cost savings and environmental benefits.

---

## Math
The most common loss for binary segmentation is **binary cross‑entropy (BCE)**:

$$
\mathcal{L}_{\text{BCE}} = -\frac{1}{N}\sum_{i=1}^{N}\Big[ y_i \log(p_i) + (1-y_i)\log(1-p_i) \Big]
$$

- $N$ – number of pixels in the mask.  
- $y_i \in \{0,1\}$ – ground‑truth label for pixel $i$ (0 = background, 1 = foreground).  
- $p_i \in (0,1)$ – predicted probability that pixel $i$ is foreground (output of a sigmoid).  

The loss penalises wrong predictions; minimizing it makes $p_i$ approach $y_i$ for every pixel.

---

## Code
Below is a minimal, runnable PyTorch example that trains a tiny segmentation net on a synthetic image.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

# 1️⃣ Create a simple synthetic image (64x64) with a white square on black background
img = np.zeros((1, 64, 64), dtype=np.float32)          # shape: (C, H, W)
mask = np.zeros_like(img)
mask[:, 20:45, 20:45] = 1.0                           # ground‑truth mask
img[:, 20:45, 20:45] = 1.0                           # same region bright in the image

# Convert to torch tensors
image = torch.from_numpy(img)                        # (1, 64, 64)
target = torch.from_numpy(mask)

# 2️⃣ Define a tiny CNN with one down‑sample and one up‑sample layer
class TinySegNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 4, kernel_size=3, padding=1)   # keep size
        self.pool  = nn.MaxPool2d(2)                            # 64→32
        self.up    = nn.Upsample(scale_factor=2, mode='nearest')# 32→64
        self.conv2 = nn.Conv2d(4, 1, kernel_size=1)             # output channel = 1

    def forward(self, x):
        x = F.relu(self.conv1(x))      # (1,4,64,64)
        x = self.pool(x)               # (1,4,32,32)
        x = self.up(x)                 # (1,4,64,64)
        x = self.conv2(x)              # (1,1,64,64)
        return torch.sigmoid(x)        # probability mask

model = TinySegNet()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
criterion = nn.BCELoss()            # binary cross‑entropy

# 3️⃣ Training loop (very short, just to illustrate)
for epoch in range(200):
    optimizer.zero_grad()
    pred = model(image.unsqueeze(0))   # add batch dim → (1,1,64,64)
    loss = criterion(pred, target.unsqueeze(0))
    loss.backward()
    optimizer.step()
    if (epoch+1) % 50 == 0:
        print(f'Epoch {epoch+1}, loss={loss.item():.4f}')

# 4️⃣ Visualise result
pred_mask = pred.detach().squeeze().numpy()
plt.subplot(1,3,1); plt.title('Image'); plt.imshow(image.squeeze(), cmap='gray')
plt.subplot(1,3,2); plt.title('GT');    plt.imshow(target.squeeze(), cmap='gray')
plt.subplot(1,3,3); plt.title('Pred'); plt.imshow(pred_mask, cmap='gray')
plt.show()
```

**Line‑by‑line explanation**

1. Import libraries.  
2. Build a 64×64 black image and draw a white square – this serves as both input and ground‑truth mask.  
3. Convert NumPy arrays to PyTorch tensors.  
4. Define `TinySegNet`: a 3‑layer CNN that downsamples with `MaxPool2d` and restores size with `Upsample`.  
5. In `forward`, apply ReLU, pool, upsample, a 1×1 convolution, and finally a sigmoid to obtain per‑pixel probabilities.  
6. Set up Adam optimizer and binary cross‑entropy loss.  
7. Run a short training loop, printing loss every 50 epochs.  
8. After training, display the original image, ground‑truth mask, and the predicted mask.

---

## Common mistakes
| Mistake | Why it hurts | Fix |
|---------|--------------|-----|
| Using **softmax** for binary segmentation | Produces a 2‑channel output; extra dimension can cause shape mismatches. | Use a single‑channel output with **sigmoid** and `BCELoss`. |
| Forgetting to **normalize** image values to `[0,1]` | Large pixel values saturate the sigmoid, slowing learning. | Divide by 255 (or use `torchvision.transforms.ToTensor`). |
| Not matching **tensor shapes** (batch, channel, height, width) | PyTorch will raise size‑mismatch errors. | Always add a batch dimension (`unsqueeze(0)`) before feeding to the model. |
| Using a **tiny dataset** without data augmentation | Model overfits and cannot generalize. | Apply random flips, rotations, or crop patches. |
| Ignoring **class imbalance** (e.g., foreground is only 5% of pixels) | BCE loss may be dominated by background, leading to poor foreground detection. | Use weighted BCE or Dice loss. |

---

## Key takeaways
- Segmentation assigns a label to **every pixel**, turning an image into a mask.  
- Binary semantic segmentation can be trained with a simple CNN and binary cross‑entropy loss.  
- The pipeline: preprocess → CNN encoder → decoder/upsample → sigmoid → mask.  
- Real‑world impact: precise pixel‑level decisions (e.g., targeted herbicide spraying).  
- Watch out for shape mismatches, proper normalization, and class imbalance.

---

## Practice
1. **Modify the network**: add a second convolutional layer before the pooling step and observe how the loss curve changes.  
2. **Multi‑class segmentation**: create a synthetic image with two shapes (e.g., circle = class 1, square = class 2). Change the network’s output channels to 2 and use `nn.CrossEntropyLoss`. Visualise both masks.  
3. **Dice loss implementation**: write a function that computes the Dice coefficient and use it as a loss instead of BCE. Compare training speed and final mask quality.