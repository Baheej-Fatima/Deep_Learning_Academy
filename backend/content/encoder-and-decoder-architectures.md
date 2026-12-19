## Learning objectives
- Understand what an **encoder** and a **decoder** are in deep learning.  
- Know why they are paired together and what problems they solve.  
- Recognize common encoder‑decoder architectures (e.g., autoencoders, seq2seq, U‑Net).  
- Be able to read and write a tiny encoder‑decoder model in PyTorch.  

## Introduction
Many AI tasks require **transforming** data from one form to another:  
- compressing an image,  
- translating a sentence,  
- turning a noisy audio clip into clean speech.  

An **encoder** takes the original input and creates a compact, information‑rich representation (often called a *latent vector*).  
A **decoder** takes that representation and tries to reconstruct the desired output.  
Together they form a **pipeline** that learns how to map input ↔︎ output without hand‑crafted rules.

## Detailed explanation
1. **Encoder** – a stack of layers (convolutional, recurrent, linear, …) that reduces dimensionality.  
   - Each layer extracts higher‑level features.  
   - The final layer outputs a vector **z** (the *code*).  

2. **Decoder** – another stack that expands **z** back to the target shape.  
   - It can be symmetric to the encoder (mirrored convolutions) or completely different (e.g., an RNN for language generation).  

3. **Training** – we define a loss that measures how close the decoder’s output is to the ground‑truth target and back‑propagate through both parts.  

4. **Why pair them?**  
   - The encoder forces the model to compress useful information.  
   - The decoder forces the compressed code to be *usable* for reconstruction, preventing the encoder from discarding important details.

## Real‑life example
**Automatic email reply generation**  
- **Input**: a customer’s email (text).  
- **Encoder**: a bidirectional LSTM reads the email and produces a single vector summarizing its meaning.  
- **Decoder**: another LSTM starts from that vector and generates a polite reply word‑by‑word.  

The system learns to “understand” the request (encoder) and then “write” an appropriate answer (decoder) without any explicit grammar rules.

## Math
The encoder is a function $E_{\theta}$ with parameters $\theta$:
$$
\mathbf{z}=E_{\theta}(\mathbf{x})
$$
where $\mathbf{x}$ is the input (e.g., an image) and $\mathbf{z}\in\mathbb{R}^d$ is the latent code.

The decoder is a function $D_{\phi}$ with parameters $\phi$:
$$
\hat{\mathbf{y}} = D_{\phi}(\mathbf{z}) = D_{\phi}(E_{\theta}(\mathbf{x}))
$$
$\hat{\mathbf{y}}$ is the model’s prediction (e.g., reconstructed image or translated sentence).

Training minimizes a loss $\mathcal{L}$, often mean‑squared error for images or cross‑entropy for sequences:
$$
\min_{\theta,\phi}\; \mathcal{L}\big(\hat{\mathbf{y}},\mathbf{y}\big)
= \min_{\theta,\phi}\; \mathcal{L}\big(D_{\phi}(E_{\theta}(\mathbf{x})),\mathbf{y}\big)
$$
Gradient descent updates both $\theta$ and $\phi$ simultaneously.

## Code
Below is a minimal **autoencoder** for MNIST digits using PyTorch.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------- Encoder ----------
class Encoder(nn.Module):
    def __init__(self, latent_dim=32):
        super().__init__()
        self.fc1 = nn.Linear(28*28, 128)   # flatten image → hidden
        self.fc2 = nn.Linear(128, latent_dim)  # hidden → latent code

    def forward(self, x):
        x = x.view(-1, 28*28)          # flatten
        x = F.relu(self.fc1(x))        # non‑linearity
        z = self.fc2(x)                # latent vector
        return z

# ---------- Decoder ----------
class Decoder(nn.Module):
    def __init__(self, latent_dim=32):
        super().__init__()
        self.fc1 = nn.Linear(latent_dim, 128)
        self.fc2 = nn.Linear(128, 28*28)

    def forward(self, z):
        x = F.relu(self.fc1(z))
        x = torch.sigmoid(self.fc2(x))   # output in [0,1]
        x = x.view(-1, 1, 28, 28)        # reshape to image
        return x

# ---------- Full autoencoder ----------
class AutoEncoder(nn.Module):
    def __init__(self, latent_dim=32):
        super().__init__()
        self.encoder = Encoder(latent_dim)
        self.decoder = Decoder(latent_dim)

    def forward(self, x):
        z = self.encoder(x)      # compress
        recon = self.decoder(z)  # reconstruct
        return recon
```

**Line‑by‑line explanation**

1. `import torch...` – load PyTorch utilities.  
2. `Encoder` class: two fully‑connected layers; first expands to 128 hidden units, second outputs the latent vector `z`.  
3. `forward` of encoder: flatten the 28×28 image, apply ReLU, produce `z`.  
4. `Decoder` mirrors the encoder: maps `z` back to 128 hidden units, then to 784 pixels; `sigmoid` squashes values to the image range.  
5. `AutoEncoder` simply chains encoder → decoder in its `forward` method.  

Training would use `nn.MSELoss()` between `recon` and the original image.

## Common mistakes
| Mistake | Why it hurts | Fix |
|---------|--------------|-----|
| **Too small latent dimension** | Model cannot store enough information → blurry reconstructions. | Start with a moderate size (e.g., 32–64) and increase if loss plateaus. |
| **Skipping activation after the encoder** | Linear encoder + linear decoder collapses to a single linear map, learning nothing useful. | Always insert a non‑linearity (ReLU, LeakyReLU, etc.). |
| **Using the same loss for all data types** | Cross‑entropy is better for binary images; MSE may be sub‑optimal for text. | Choose loss that matches output distribution. |
| **Forgetting to detach gradients in seq2seq teacher forcing** | Causes exploding gradients. | Use `torch.no_grad()` on the target sequence when needed. |

## Key takeaways
- An encoder compresses input to a latent code; a decoder expands that code to the desired output.  
- The pair is trained end‑to‑end with a loss that measures reconstruction quality.  
- Architectures can be symmetric (autoencoders) or asymmetric (seq2seq, image‑to‑text).  
- Small design choices (latent size, activations, loss) dramatically affect performance.  

## Practice
1. **Modify the autoencoder** above to use convolutional layers instead of fully‑connected ones. Hint: `nn.Conv2d` for encoder, `nn.ConvTranspose2d` for decoder.  
2. **Implement a simple seq2seq model** that translates a list of integers `[1,2,3]` → `[3,2,1]`. Use an LSTM encoder and an LSTM decoder with teacher forcing.  
3. **Experiment with latent size**: train the provided autoencoder with `latent_dim = 2` and plot the 2‑D latent vectors for the test set. What pattern do you observe?