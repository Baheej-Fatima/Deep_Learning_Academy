## Learning objectives
- Understand what a **Variational Autoencoder (VAE)** is and how it differs from a regular autoencoder.  
- Grasp the intuition behind the *encoder*, *decoder*, and the *latent space* distribution.  
- Follow the key mathematical ideas (KL‑divergence, reconstruction loss) without getting lost in heavy derivations.  
- Build and run a tiny VAE in PyTorch.  
- Identify common pitfalls when training VAEs.  

---

## Introduction
An autoencoder learns to compress data (e.g., images) into a short code and then reconstruct the original data from that code. A **Variational Autoencoder** adds a probabilistic twist: instead of mapping each input to a single point in the latent space, it maps it to a *distribution* (usually a Gaussian). This allows us to **sample** new, realistic data points by drawing from the latent distribution and feeding the sample to the decoder. VAEs are a cornerstone of generative deep learning because they combine reconstruction ability with a smooth, continuous latent space.

---

## Detailed explanation
1. **Encoder network**  
   - Takes an input $x$ (e.g., a 28×28 image).  
   - Outputs two vectors: $\mu(x)$ (mean) and $\sigma(x)$ (standard deviation).  
   - These parameters define a Gaussian $q_\phi(z|x)=\mathcal{N}(z;\mu(x),\operatorname{diag}(\sigma^2(x)))$ over the latent variable $z$.

2. **Reparameterization trick**  
   - To back‑propagate through sampling, we write  
     $$z = \mu(x) + \sigma(x) \odot \epsilon,\qquad \epsilon \sim \mathcal{N}(0, I)$$  
   - $\epsilon$ is random noise; $\odot$ denotes element‑wise multiplication.  
   - This makes the sampling operation differentiable with respect to $\mu$ and $\sigma$.

3. **Decoder network**  
   - Receives a latent sample $z$ and outputs parameters of a distribution over the reconstruction $\hat{x}$ (often a Bernoulli for binary images).  
   - The decoder learns $p_\theta(x|z)$, i.e., how likely a given $x$ is given $z$.

4. **Loss function**  
   - **Reconstruction loss**: measures how well $\hat{x}$ matches the original $x$ (e.g., binary cross‑entropy).  
   - **KL‑divergence**: forces $q_\phi(z|x)$ to stay close to a simple prior $p(z)=\mathcal{N}(0, I)$.  
   - Total loss:  
     $$\mathcal{L}(x) = \underbrace{\mathbb{E}_{q_\phi(z|x)}[-\log p_\theta(x|z)]}_{\text{reconstruction}} + \underbrace{D_{\text{KL}}\!\big(q_\phi(z|x)\,\|\,p(z)\big)}_{\text{regularisation}}$$  

---

## Real-life example
Imagine a **fashion retailer** that wants to generate new clothing designs. They have thousands of shirt images. A VAE learns a latent space where each point corresponds to a plausible shirt style. By sampling points near existing designs, the retailer can quickly generate fresh patterns that still look realistic, helping designers explore variations without drawing each one from scratch.

---

## Math
- **Gaussian encoder output**: $\mu \in \mathbb{R}^d$, $\sigma \in \mathbb{R}^d_{>0}$ (both produced by fully‑connected layers).  
- **KL‑divergence between two Gaussians** (encoder vs. standard normal):  
  $$D_{\text{KL}} = \frac{1}{2}\sum_{i=1}^{d}\Big( \sigma_i^2 + \mu_i^2 - 1 - \log \sigma_i^2 \Big)$$  
  - $\mu_i$ = i‑th component of the mean vector.  
  - $\sigma_i$ = i‑th component of the standard‑deviation vector.  

- **Reconstruction loss** (binary cross‑entropy for each pixel):  
  $$\text{BCE}(x,\hat{x}) = -\sum_{j} \big[ x_j \log \hat{x}_j + (1-x_j)\log(1-\hat{x}_j) \big]$$  

The total loss is the sum of the two terms above, averaged over a mini‑batch.

---

## Code
```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms

# ---------- Model ----------
class VAE(nn.Module):
    def __init__(self, latent_dim=2):
        super().__init__()
        # encoder
        self.fc1 = nn.Linear(28*28, 400)
        self.fc_mu = nn.Linear(400, latent_dim)      # mean
        self.fc_logvar = nn.Linear(400, latent_dim)  # log-variance

        # decoder
        self.fc3 = nn.Linear(latent_dim, 400)
        self.fc4 = nn.Linear(400, 28*28)

    def encode(self, x):
        h = F.relu(self.fc1(x))
        return self.fc_mu(h), self.fc_logvar(h)   # μ, logσ²

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5*logvar)               # σ
        eps = torch.randn_like(std)               # ε ~ N(0, I)
        return mu + eps*std                       # z

    def decode(self, z):
        h = F.relu(self.fc3(z))
        return torch.sigmoid(self.fc4(h))         # reconstruction probs

    def forward(self, x):
        mu, logvar = self.encode(x.view(-1, 28*28))
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

# ---------- Loss ----------
def loss_function(recon_x, x, mu, logvar):
    BCE = F.binary_cross_entropy(recon_x, x.view(-1, 28*28), reduction='sum')
    # KL term (closed form)
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return BCE + KLD

# ---------- Training loop (one epoch) ----------
device = torch.device('cpu')
model = VAE().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

train_loader = torch.utils.data.DataLoader(
    datasets.MNIST('.', train=True, download=True,
                   transform=transforms.ToTensor()),
    batch_size=128, shuffle=True)

model.train()
for x, _ in train_loader:
    x = x.to(device)
    optimizer.zero_grad()
    recon, mu, logvar = model(x)
    loss = loss_function(recon, x, mu, logvar)
    loss.backward()
    optimizer.step()
```
**Line‑by‑line notes**
1. Import PyTorch and MNIST utilities.  
2. Define `VAE` with an encoder (two linear layers) that outputs mean and log‑variance.  
3. `reparameterize` implements the trick $z = \mu + \sigma \epsilon$.  
4. Decoder maps $z$ back to image space and applies a sigmoid to get pixel probabilities.  
5. `loss_function` combines binary cross‑entropy (reconstruction) and the KL term.  
6. Training loop: forward pass, compute loss, back‑prop, optimizer step.

---

## Common mistakes
| Mistake | Why it hurts | Fix |
|---------|--------------|-----|
| Forgetting to use `logvar` (log‑variance) instead of variance directly | Numerical instability, negative variances | Compute `std = torch.exp(0.5*logvar)`. |
| Using a too‑large latent dimension | Latent space becomes noisy; generated samples look blurry | Start with 2–10 dimensions, increase only after checking recon quality. |
| Ignoring the KL term (setting weight to 0) | Latent vectors no longer follow the prior; sampling fails. | Keep the KL term; optionally anneal its weight during early epochs. |
| Not normalising input images to [0,1] | BCE expects probabilities; loss explodes. | Use `transforms.ToTensor()` which scales MNIST to [0,1]. |

---

## Key takeaways
- A VAE learns **probabilistic** encodings, enabling **sampling** of new data.  
- The **reparameterization trick** makes stochastic sampling compatible with gradient descent.  
- The loss balances **reconstruction quality** and **latent regularisation** (KL‑divergence).  
- Small architectural choices (latent size, KL weight) dramatically affect generation quality.  

---

## Practice
1. **Latent dimension experiment**: Train the VAE with latent sizes 2, 5, and 20. Plot the 2‑D latent space for the size‑2 model and describe how well different digit classes separate.  
2. **KL annealing**: Modify the loss to multiply the KL term by a factor that linearly increases from 0 to 1 over the first 10 epochs. Observe the effect on reconstruction loss and sample quality.  
3. **Conditional VAE**: Extend the model to condition on the digit label (e.g., concatenate a one‑hot label to the encoder output before the decoder). Generate a “3” by sampling from the prior and feeding the label for “3”. Explain the changes you made.