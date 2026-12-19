## Learning objectives
- Understand what a convolution operation does to an image.  
- Know why and how pooling reduces data size while keeping important features.  
- Be able to compute the output size of a convolution and a pooling layer.  
- Write a tiny PyTorch (or NumPy) script that applies a convolution and a pooling layer to a picture.  

## Introduction
In computer vision a model must “see” patterns such as edges, corners or textures.  
Human eyes do this by scanning the scene with small receptive fields.  
Convolutional Neural Networks (CNNs) copy this idea: they slide a small filter (kernel) over the whole image, multiply overlapping pixels, sum the results, and produce a new, smaller image called a **feature map**.  
After a few convolutions the network often applies **pooling** to shrink the feature map, making the representation more robust to small shifts and reducing computation.

## Detailed explanation
1. **Kernel (filter)** – a tiny matrix of learnable numbers, e.g. a $3\times3$ array.  
2. **Stride** – how many pixels the kernel jumps each step. Stride = 1 means the kernel moves one pixel at a time; stride = 2 skips every other pixel.  
3. **Padding** – adding extra rows/columns (usually zeros) around the image so the kernel can touch the border.  
4. **Convolution** – for each position, multiply the kernel values with the underlying image pixels, sum them, and store the sum in the output map.  
5. **Pooling** – after convolution we often replace a small region (e.g., $2\times2$) with a single number: the **maximum** (max‑pool) or the **average** (avg‑pool). This halves the height and width while preserving the strongest response.

## Real‑life example
Imagine a security camera that must detect whether a person is carrying a backpack.  
The camera first runs a convolution that highlights vertical edges (the strap).  
Then a max‑pooling layer looks at $2\times2$ blocks and keeps only the strongest edge response in each block.  
Even if the person moves a few centimeters left or right, the pooled map still shows a strong response where the strap is, allowing the downstream classifier to recognise the backpack reliably.

## Math
For a 2‑D convolution:

$$
\text{output\_height} = \left\lfloor \frac{H + 2P - K}{S} \right\rfloor + 1,
\qquad
\text{output\_width}  = \left\lfloor \frac{W + 2P - K}{S} \right\rfloor + 1
$$

- $H$, $W$: input height and width.  
- $K$: kernel size (assume square, e.g., $K=3$).  
- $S$: stride.  
- $P$: padding size (number of zero rows/columns added on each side).  
- $\lfloor \cdot \rfloor$: floor (round down).

For a $2\times2$ max‑pool with stride = 2 and no padding:

$$
\text{pooled\_height} = \left\lfloor \frac{\text{output\_height}}{2} \right\rfloor,
\qquad
\text{pooled\_width}  = \left\lfloor \frac{\text{output\_width}}{2} \right\rfloor .
$$

## Code
Below is a minimal PyTorch example that creates a $5\times5$ grayscale image, applies a $3\times3$ edge‑detecting kernel, and then a $2\times2$ max‑pool.

```python
import torch
import torch.nn.functional as F

# 1️⃣ Create a dummy 5x5 image (batch=1, channel=1, height=5, width=5)
image = torch.tensor([[[[0, 0, 0, 0, 0],
                        [0, 1, 2, 1, 0],
                        [0, 2, 4, 2, 0],
                        [0, 1, 2, 1, 0],
                        [0, 0, 0, 0, 0]]]], dtype=torch.float32)

# 2️⃣ Define a 3x3 Sobel‑like kernel that detects vertical edges
kernel = torch.tensor([[[[-1., 0., 1.],
                         [-2., 0., 2.],
                         [-1., 0., 1.]]]])

# 3️⃣ Convolution: stride=1, padding=1 to keep size 5x5
conv_out = F.conv2d(image, kernel, stride=1, padding=1)

# 4️⃣ Max‑pooling: 2x2 window, stride=2 → output size 2x2
pooled_out = F.max_pool2d(conv_out, kernel_size=2, stride=2)

print("Convolution output:\n", conv_out.squeeze())
print("\nPooled output:\n", pooled_out.squeeze())
```

**Line‑by‑line explanation**

1. Import PyTorch and functional API.  
2. `image` is a 4‑D tensor: `[batch, channel, height, width]`.  
3. `kernel` is also 4‑D: `[out_channels, in_channels, kH, kW]`.  
4. `F.conv2d` slides the kernel over the image, adds zero padding (`padding=1`) so the output stays $5\times5$.  
5. `F.max_pool2d` takes non‑overlapping $2\times2$ blocks and keeps the maximum value, halving each spatial dimension.  
6. `squeeze()` removes singleton dimensions for nicer printing.

## Common mistakes
| Mistake | Why it happens | Fix |
|---------|----------------|-----|
| Forgetting padding | Output shrinks unexpectedly | Add `padding = (kernel_size‑1)//2` for “same” size. |
| Using stride > 1 in both conv and pool unintentionally | Output becomes too small, losing information | Check stride values; usually keep conv stride = 1, pool stride = kernel size. |
| Mixing up channel order (e.g., height‑width‑channel) | PyTorch expects `[N, C, H, W]` | Always shape tensors as `[batch, channel, height, width]`. |
| Applying pooling before convolution | Pooling removes raw pixel detail that conv needs | Convolve first, then pool. |

## Key takeaways
- Convolution extracts local patterns by sliding a learnable filter over the image.  
- Padding controls whether the output keeps the original size.  
- Stride determines how much we down‑sample during convolution.  
- Pooling further reduces spatial size, making the representation invariant to small translations.  
- Correct tensor shapes and parameter choices are essential for expected output dimensions.

## Practice
1. **Size calculation**:  
   An input image is $32\times32$, kernel $5\times5$, stride = 2, padding = 0. Compute the output height and width.

2. **Implement average pooling**:  
   Modify the code above to use `F.avg_pool2d` instead of `max_pool2d`. What differences do you observe in the pooled values?

3. **Multiple filters**:  
   Create a convolution layer with **8** different $3\times3$ kernels (randomly initialized) and apply it to a $28\times28$ image (no padding, stride = 1). How many feature maps do you obtain, and what is each map’s size? (You can use `torch.nn.Conv2d` for this.)