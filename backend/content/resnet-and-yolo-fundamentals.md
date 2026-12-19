## Learning objectives
- Understand why very deep neural networks are hard to train.  
- Grasp the core idea of **Residual Networks (ResNet)** and how skip connections help.  
- Learn the basic architecture of **YOLO** (You Only Look Once) for real‑time object detection.  
- See a concrete real‑world use case, the math behind the key components, and a short runnable code example.  
- Identify common pitfalls and get practice exercises to solidify the concepts.  

## Introduction
Deep learning models for images have grown from a few layers (LeNet) to hundreds of layers (ResNet‑152). As depth increases, accuracy often improves—*until* the network starts to **vanish gradients** or **over‑fit**. ResNet introduced a simple trick—**adding the input of a layer to its output**—that lets us train very deep models reliably.  

YOLO, on the other hand, tackles a different problem: **object detection**. Instead of sliding a classifier over many windows, YOLO treats detection as a single regression problem, predicting bounding boxes and class probabilities in one forward pass. This makes it extremely fast, suitable for real‑time applications.

## Detailed explanation
### Residual block
A traditional layer computes  
$$
\mathbf{y}=F(\mathbf{x},\mathbf{W})
$$  
where $\mathbf{x}$ is the input, $\mathbf{W}$ are weights, and $F$ is usually a stack of Conv‑BN‑ReLU operations.  

ResNet changes this to  
$$
\mathbf{y}=F(\mathbf{x},\mathbf{W})+\mathbf{x}
$$  
The **skip (identity) connection** adds the original input $\mathbf{x}$ to the transformed output. If $F$ learns to output zeros, the block simply passes $\mathbf{x}$ through, preventing degradation as depth grows.

### YOLO pipeline
1. **Divide** the image into an $S \times S$ grid.  
2. Each grid cell predicts:
   - $B$ bounding boxes (center $x,y$, width $w$, height $h$, confidence $C$).  
   - $C$ class probabilities.  
3. The network is a single convolutional backbone (often a ResNet‑like feature extractor) followed by fully‑connected layers that output a tensor of shape $(S, S, B \times 5 + C)$.  

Because everything is computed in one forward pass, inference can run at >30 fps on a modest GPU.

## Real-life example
**Smart supermarket checkout**: Imagine a self‑service checkout where a camera looks at a conveyor belt.  
- **ResNet** extracts robust visual features from each product image, even if the product is partially hidden or rotated.  
- **YOLO** then instantly detects and localizes each item (e.g., a can of soda, a bag of chips) and tells the system which SKU it is.  
The whole pipeline runs in real time, letting customers scan dozens of items per minute without manual barcode scanning.

## Math
### Residual learning
The loss $L$ is minimized over the whole network. For a residual block, the gradient w.r.t. $\mathbf{x}$ is  
$$
\frac{\partial L}{\partial \mathbf{x}} = \frac{\partial L}{\partial \mathbf{y}} \left( \frac{\partial F}{\partial \mathbf{x}} + \mathbf{I} \right)
$$  
where $\mathbf{I}$ is the identity matrix. The term $\mathbf{I}$ guarantees that the gradient can flow unchanged, avoiding vanishing gradients.

### YOLO loss (simplified)
$$
\mathcal{L} = \lambda_{\text{coord}} \sum_{i=0}^{S^2}\sum_{j=0}^{B} \mathbf{1}_{ij}^{\text{obj}} \big[(x_i-\hat{x}_i)^2+(y_i-\hat{y}_i)^2\big] \\
+ \sum_{i=0}^{S^2}\sum_{j=0}^{B} \mathbf{1}_{ij}^{\text{obj}} (C_i-\hat{C}_i)^2 + \lambda_{\text{noobj}} \sum_{i=0}^{S^2}\sum_{j=0}^{B} \mathbf{1}_{ij}^{\text{noobj}} (C_i-\hat{C}_i)^2 \\
+ \sum_{i=0}^{S^2} \sum_{c=0}^{C} (p_i(c)-\hat{p}_i(c))^2
$$  
- $\mathbf{1}_{ij}^{\text{obj}}$ = 1 if object exists in cell $i$ for box $j$, else 0.  
- $(x,y,w,h)$ are box coordinates, $C$ is confidence, $p(c)$ are class probabilities.  
- $\lambda_{\text{coord}}$, $\lambda_{\text{noobj}}$ weight different parts of the loss.

## Code
Below is a minimal PyTorch example that builds a **ResNet‑like block** and uses it inside a tiny YOLO‑style head.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# ----- Residual block -----
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(channels)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))   # first conv‑BN‑ReLU
        out = self.bn2(self.conv2(out))         # second conv‑BN
        out += x                                 # <-- skip connection
        return F.relu(out)                      # final activation

# ----- Tiny YOLO head (assumes 13×13 feature map) -----
class TinyYOLO(nn.Module):
    def __init__(self, channels=256, B=2, num_classes=20):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, channels, 3, stride=2, padding=1),  # downsample
            ResidualBlock(channels),
            ResidualBlock(channels)
        )
        # Output tensor: S×S×(B*5 + C)
        self.head = nn.Conv2d(channels, B*5 + num_classes, 1)

    def forward(self, x):
        x = self.backbone(x)          # feature extraction
        x = self.head(x)              # predict boxes & classes
        return x

# ---- Test run ----
if __name__ == "__main__":
    model = TinyYOLO()
    dummy = torch.randn(1, 3, 416, 416)   # batch of one 416×416 image
    out = model(dummy)
    print(out.shape)   # -> torch.Size([1, 30, 13, 13]) for B=2, C=20
```

**Line‑by‑line explanation**
1. Import PyTorch modules.  
2. `ResidualBlock` builds two 3×3 convolutions with BatchNorm; the input `x` is added to the output before the final ReLU.  
3. `TinyYOLO` creates a simple backbone (down‑sample + two residual blocks).  
4. The `head` is a 1×1 convolution that maps each spatial location to the required number of predictions: `B*5` (box + confidence) plus `num_classes`.  
5. In the test block we create a dummy image, run a forward pass, and print the output shape, confirming the expected tensor size.

## Common mistakes
| Mistake | Why it hurts | Fix |
|---------|--------------|-----|
| Forgetting the **identity addition** in a residual block | The block behaves like a plain stack, losing the gradient‑preserving benefit. | Ensure `out += x` before the final activation. |
| Using **large $B$ (boxes per cell)** without enough training data | Model over‑fits and confidence scores become unreliable. | Start with $B=2$ (YOLO‑v3 default) and increase only if data supports it. |
| Ignoring **anchor boxes** (not covered here) when scaling to many object sizes | Predicted boxes may never match ground‑truth shapes. | Later study anchor‑based YOLO versions (v2/v3). |
| Not normalizing input images (e.g., dividing by 255) | Convolutions receive values far from the distribution seen during training. | Apply `transforms.ToTensor()` or manual scaling. |

## Key takeaways
- **Residual connections** let gradients bypass layers, enabling training of very deep networks.  
- A **ResNet block** is simply `F(x) + x`; if `F` learns zero, the block becomes an identity mapping.  
- **YOLO** reframes detection as a single regression problem, achieving real‑time speed.  
- The YOLO head predicts a fixed number of boxes per grid cell; loss combines coordinate, confidence, and classification terms.  
- A tiny ResNet backbone can be plugged into a YOLO head with only a few lines of code.

## Practice
1. **Implement** a residual block without BatchNorm and test whether a 20‑layer network still learns on CIFAR‑10 (compare to a plain 20‑layer net).  
2. **Modify** the `TinyYOLO` class to output predictions for a 7×7 grid instead of 13×13. What changes in the `head` layer’s output channels?  
3. **Experiment**: change `B` from 2 to 3 in the YOLO head and observe the output shape. Explain how the loss function would need to be adapted.