## Learning objectives
- Recognize the main building blocks of a Convolutional Neural Network (CNN).  
- Understand why classic CNN architectures (LeNet, AlexNet, VGG, ResNet) were designed the way they are.  
- Translate an architecture diagram into a sequence of layers in code.  
- Identify when to use a simple CNN versus a deeper, residual network.  

## Introduction
Computer vision tasks such as image classification, object detection, and segmentation rely heavily on **Convolutional Neural Networks**.  
A CNN is a stack of layers that automatically learn spatial features (edges, textures, object parts) directly from raw pixel values.  
In this lesson we will walk through the evolution of CNN architectures, from the first practical network (LeNet‑5) to modern deep models (ResNet), and see how each design choice solves a specific problem.

## Detailed explanation
1. **Convolution layer** – slides a small filter (kernel) over the image, computing a dot product at every location.  
2. **Activation** – usually ReLU ($\text{ReLU}(x)=\max(0,x)$) adds non‑linearity.  
3. **Pooling** – reduces spatial size (e.g., max‑pooling) to make the representation more compact and invariant to small shifts.  
4. **Fully‑connected (FC) layer** – after several conv‑pool blocks, the feature map is flattened and fed to a dense classifier.  

### Evolution of architectures
| Architecture | Year | Key ideas |
|--------------|------|-----------|
| **LeNet‑5** | 1998 | Small (5 conv layers), sigmoid/tanh activations, used for handwritten digit recognition. |
| **AlexNet** | 2012 | Deeper (8 layers), ReLU, dropout, GPU training, introduced **local response normalization**. |
| **VGG‑16/19** | 2014 | Uniform 3×3 kernels, very deep (16–19 layers), simple stacking of conv‑pool blocks. |
| **ResNet‑50** | 2015 | **Residual connections** (skip connections) that let gradients flow through very deep nets (50+ layers). |

Each step addresses a limitation of the previous design:
- **Depth** → more expressive features.  
- **ReLU** → faster training, avoids vanishing gradients.  
- **Dropout** → reduces over‑fitting.  
- **Residuals** → solve the “degradation problem” where adding layers hurts performance.

## Real-life example
Imagine a **factory that sorts fruits** on a conveyor belt. A camera captures each fruit, and a CNN decides whether it is an apple, orange, or banana.  
- Early layers detect simple edges (the round shape of an apple).  
- Mid layers recognize textures (the speckled skin of an orange).  
- The final layers combine these cues to output the correct class.  
If the factory upgrades to a new line with many fruit varieties, a deeper network like ResNet can learn subtle differences (e.g., green vs. red apples) without needing a hand‑crafted feature extractor.

## Math
The core operation of a convolutional layer is:

$$
\mathbf{Y}_{i,j,k} = \sum_{c=1}^{C_{\text{in}}}\sum_{u=1}^{K_h}\sum_{v=1}^{K_w}
\mathbf{X}_{i+u-1,\,j+v-1,\,c}\; \mathbf{W}_{u,v,c,k} + b_k
$$

- $\mathbf{X}$: input feature map (height $H$, width $W$, channels $C_{\text{in}}$).  
- $\mathbf{W}$: learnable kernel of size $K_h \times K_w \times C_{\text{in}} \times C_{\text{out}}$.  
- $b_k$: bias for output channel $k$.  
- $\mathbf{Y}$: output feature map (after convolution).  

After convolution we apply ReLU:

$$
\mathbf{Z}_{i,j,k} = \max\big(0,\; \mathbf{Y}_{i,j,k}\big)
$$

A residual block adds the input $\mathbf{Z}$ to the output of a few conv layers:

$$
\mathbf{H} = \text{ReLU}\big(\mathbf{Z} + \mathcal{F}(\mathbf{Z})\big)
$$

where $\mathcal{F}$ denotes the stacked conv‑BN‑ReLU operations inside the block.

## Code
Below is a minimal **PyTorch** implementation of a tiny VGG‑like network (3 conv layers + 1 FC layer). It can be run as‑is.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# 1️⃣ Define the model
class SimpleVGG(nn.Module):
    def __init__(self, num_classes=10):
        super(SimpleVGG, self).__init__()
        # three 3×3 conv layers, each followed by ReLU and max‑pool
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)          # halves H and W
        self.fc = nn.Linear(128 * 4 * 4, num_classes)  # assumes input 32×32

    def forward(self, x):
        # → conv → ReLU → pool
        x = self.pool(F.relu(self.conv1(x)))   # size: (32,16,16)
        x = self.pool(F.relu(self.conv2(x)))   # size: (64,8,8)
        x = self.pool(F.relu(self.conv3(x)))   # size: (128,4,4)
        x = x.view(x.size(0), -1)              # flatten
        x = self.fc(x)                         # logits
        return x

# 2️⃣ Create a random batch and run it
model = SimpleVGG()
dummy_input = torch.randn(8, 3, 32, 32)   # batch of 8 RGB images, 32×32
logits = model(dummy_input)
print(logits.shape)   # → torch.Size([8, 10])
```

**Line‑by‑line explanation**
1. Import PyTorch modules.  
2. `SimpleVGG` inherits from `nn.Module`.  
3. `nn.Conv2d` creates learnable 3×3 filters; `padding=1` keeps spatial size.  
4. `nn.MaxPool2d(2,2)` reduces height/width by a factor of 2.  
5. The fully‑connected layer expects the flattened feature map size (`128 * 4 * 4`).  
6. In `forward`, each conv layer is followed by ReLU (`F.relu`) and pooling.  
7. `x.view` reshapes the tensor to `[batch, features]`.  
8. The final linear layer outputs class scores (logits).  

## Common mistakes
- **Forgetting padding**: without `padding=1`, each 3×3 conv shrinks the image, quickly leading to size‑0 tensors.  
- **Mismatched dimensions** in the FC layer – always compute the product of channels × height × width after the last pooling step.  
- **Using sigmoid/tanh** instead of ReLU in deep nets – slows training and can cause vanishing gradients.  
- **Skipping BatchNorm** in very deep models – gradients become unstable; BatchNorm mitigates this.  

## Key takeaways
- CNNs consist of repeated **conv → activation → pooling** blocks.  
- Architecture design (depth, kernel size, skip connections) directly addresses training difficulties.  
- Modern nets like ResNet use **residual connections** to enable hundreds of layers without gradient loss.  
- Translating an architecture diagram into code is straightforward once you know the building blocks.  

## Practice
1. **Shape calculation**:  
   Given an input of size `(3, 64, 64)` and a conv layer with `kernel=5`, `stride=2`, `padding=0`, compute the output height and width.

2. **Modify the code**:  
   Add a Batch Normalization layer after each convolution in the `SimpleVGG` model and verify that the network still runs.

3. **Design a tiny residual block**:  
   Write a PyTorch `nn.Module` that implements a two‑layer residual block (conv‑BN‑ReLU → conv‑BN) with an identity skip connection. Test it on a random tensor of shape `(4, 64, 8, 8)`.