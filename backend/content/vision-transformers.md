## Learning objectives
- Understand why transformers, originally designed for language, can be applied to images.  
- Describe the main components of a Vision Transformer (ViT): patch embedding, positional encoding, multi‑head self‑attention, and classification head.  
- Follow the data flow from a raw image to a class prediction.  
- Implement a minimal ViT in PyTorch and train it on a tiny dataset.  
- Identify common pitfalls when using ViT models.

## Introduction
Convolutional Neural Networks (CNNs) have dominated computer vision for years, but they rely on local kernels and weight sharing. Transformers, which excel at modeling long‑range relationships in text, can also capture global interactions in images. A **Vision Transformer (ViT)** splits an image into a sequence of patches, treats each patch as a “token”, and feeds the token sequence to a standard transformer encoder. The result: a model that sees the whole picture at once, without any convolutional layers.

## Detailed explanation
1. **Patch extraction** – An image of size $H \times W \times C$ (height, width, channels) is divided into non‑overlapping patches of size $P \times P$.  
   Number of patches: $N = \frac{H \times W}{P^2}$.

2. **Patch embedding** – Each patch is flattened (size $P^2 C$) and linearly projected to a vector of dimension $D$:
   $$\mathbf{z}_0^{(i)} = \mathbf{W}_e \, \text{vec}(\text{patch}_i) + \mathbf{b}_e,$$
   where $\mathbf{W}_e \in \mathbb{R}^{D \times (P^2 C)}$.

3. **Class token** – A learnable vector $\mathbf{[CLS]} \in \mathbb{R}^D$ is prepended to the patch sequence. After the transformer, this token holds the image‑level representation used for classification.

4. **Positional encoding** – Since transformers are permutation‑invariant, we add a fixed or learnable positional vector $\mathbf{p}_i$ to each token:
   $$\mathbf{z}_0^{(i)} \leftarrow \mathbf{z}_0^{(i)} + \mathbf{p}_i.$$

5. **Transformer encoder** – The sequence passes through $L$ identical layers, each containing:
   - **Multi‑head self‑attention (MHSA)**: lets every patch attend to every other patch.
   - **Feed‑forward network (FFN)**: two linear layers with a non‑linearity (usually GELU) in between.
   - **LayerNorm** and **residual connections** around both sub‑layers.

6. **Classification head** – The final hidden state of the class token, $\mathbf{z}_L^{(\text{CLS})}$, is fed to a linear layer to produce logits for $K$ classes:
   $$\hat{\mathbf{y}} = \mathbf{W}_c \mathbf{z}_L^{(\text{CLS})} + \mathbf{b}_c.$$

## Real‑life example
Imagine a retail store that wants to automatically detect whether a shelf is fully stocked. A camera captures a picture of the shelf; the ViT splits the picture into patches (each patch might contain a single product). Because every patch can “talk” to every other patch via self‑attention, the model can understand the overall layout—recognizing missing items even if they are far apart. This global reasoning is harder for a CNN that only looks at local neighborhoods at each layer.

## Math
The core of ViT is the scaled dot‑product attention:
$$
\text{Attention}(\mathbf{Q},\mathbf{K},\mathbf{V}) = \text{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}\right)\mathbf{V},
$$
where  
- $\mathbf{Q},\mathbf{K},\mathbf{V} \in \mathbb{R}^{N \times d_k}$ are query, key, and value matrices obtained by linear projections of the input tokens,  
- $d_k$ is the dimension of each head, and  
- $\sqrt{d_k}$ scales the dot product to keep gradients stable.

Multi‑head attention concatenates $h$ such heads and projects back to $D$ dimensions.

## Code
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class MiniViT(nn.Module):
    def __init__(self, img_size=32, patch_size=8, dim=64,
                 depth=2, heads=4, num_classes=10):
        super().__init__()
        assert img_size % patch_size == 0, "Image must be divisible by patch size"
        self.num_patches = (img_size // patch_size) ** 2

        # 1. Patch embedding
        self.patch_embed = nn.Linear(patch_size * patch_size * 3, dim)

        # 2. Class token & positional embedding
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches + 1, dim))

        # 3. Transformer encoder blocks
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=dim,
                                       nhead=heads,
                                       dim_feedforward=dim*4,
                                       activation='gelu')
            for _ in range(depth)
        ])

        # 4. Classification head
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x):
        B, C, H, W = x.shape                     # batch, channels, height, width
        # extract patches
        x = x.unfold(2, 8, 8).unfold(3, 8, 8)    # (B, C, N_h, N_w, 8, 8)
        x = x.contiguous().view(B, C, -1, 8*8)   # (B, C, N, 64)
        x = x.permute(0, 2, 1, 3).reshape(B, self.num_patches, -1)  # (B, N, C*64)
        x = self.patch_embed(x)                 # (B, N, dim)

        # prepend class token
        cls = self.cls_token.expand(B, -1, -1)   # (B,1,dim)
        x = torch.cat((cls, x), dim=1)           # (B, N+1, dim)

        # add positional embedding
        x = x + self.pos_embed

        # transformer blocks
        for blk in self.blocks:
            x = blk(x)

        # classification using the class token
        cls_final = x[:, 0]                      # (B, dim)
        return self.head(cls_final)

# Quick test
model = MiniViT()
dummy = torch.randn(4, 3, 32, 32)   # batch of 4 RGB images 32x32
logits = model(dummy)
print(logits.shape)                # -> torch.Size([4, 10])
```
*Line‑by‑line*:  
1‑2 import PyTorch.  
4‑23 define a tiny ViT with configurable size.  
7‑9 compute number of patches.  
12‑13 linear layer turns each flattened patch into a $dim$‑dim vector.  
16‑17 learnable class token and positional vectors.  
20‑24 create `depth` transformer encoder layers (PyTorch already implements MHSA + FFN).  
27‑28 final linear layer maps the class token to class scores.  
31‑38 reshape the image into patches (`unfold`).  
40‑41 embed patches.  
44‑46 add class token and positions.  
48‑50 pass through encoder blocks.  
53‑55 extract the class token and produce logits.  

## Common mistakes
| Mistake | Why it hurts | Fix |
|---------|--------------|-----|
| Using too large a patch size (e.g., $P=32$ on a $224\times224$ image) | Very few tokens → loss of fine details | Choose $P$ such that $N$ is at least a few hundred (e.g., $P=16$). |
| Forgetting positional encoding | Transformer cannot distinguish patch order | Add learnable or sinusoidal positions. |
| Training ViT from scratch on a tiny dataset | ViT needs lots of data to learn good attention patterns | Start from a pretrained checkpoint or use heavy data augmentation. |
| Not normalizing inputs (e.g., forgetting ImageNet mean/std) | Attention values become unstable | Apply the same normalization used during pre‑training. |

## Key takeaways
- ViT treats an image as a sequence of flattened patches, enabling the use of the standard transformer architecture.  
- The class token aggregates global information after self‑attention.  
- Positional embeddings are essential because transformers lack inherent order.  
- ViTs excel when large datasets or strong pre‑training are available; otherwise, they may underperform CNNs.  

## Practice
1. **Patch counting**: For a $128\times128$ RGB image with patch size $16$, compute the number of patches and the dimension of each flattened patch vector.  
2. **Attention shape**: In a ViT layer with $N=196$ tokens, $D=768$, and $h=12$ heads, what are the shapes of the query, key, and value matrices for one head?  
3. **Implementation tweak**: Modify the code above to use sinusoidal positional encodings instead of learnable ones. Verify that the model still runs on a dummy batch.