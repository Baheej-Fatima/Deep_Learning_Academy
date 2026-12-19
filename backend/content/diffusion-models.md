## Learning objectives
- Understand the basic idea behind diffusion models and how they generate data.  
- Grasp the two main phases: **forward (noise) process** and **reverse (denoising) process**.  
- See a concrete real‑world use case (image generation for product design).  
- Follow the key mathematical formulas and what each symbol means.  
- Run a minimal PyTorch implementation and modify it.  
- Recognize common pitfalls when training or sampling.  
- Summarize the core concepts and practice them.

---

## Introduction
Diffusion models are a class of generative models that create new data (e.g., images, audio) by **gradually removing noise** from a random starting point.  
Think of it like a photograph that has been blurred step‑by‑step; the model learns how to reverse that blur until the original picture reappears.  
Because the reverse process can be sampled from pure random noise, diffusion models can produce highly realistic samples and have become popular for image synthesis (e.g., DALL·E 2, Stable Diffusion).

---

## Detailed explanation
1. **Forward (noise) process** – a fixed Markov chain that adds a tiny amount of Gaussian noise at each step $t = 1,\dots,T$. After many steps the data looks like pure white noise.  
2. **Reverse (denoising) process** – a learned Markov chain that predicts how to subtract the noise at each step, moving from noise back to a data sample.  
3. The model is trained to predict the *noise* added at each step (or equivalently the original clean data).  
4. During generation we start from a random Gaussian tensor and apply the learned reverse steps, producing a new sample.

---

## Real-life example
A furniture company wants to quickly prototype new chair designs. Designers sketch a rough shape, then a diffusion model trained on existing chair images **adds realistic textures, shadows, and material properties**. The model starts from random noise and, after the reverse diffusion steps, outputs a photorealistic rendering of a plausible new chair. This speeds up the design cycle because engineers can evaluate many variations without manually rendering each one.

---

## Math
The forward process adds Gaussian noise:

$$
q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) = \mathcal{N}\big(\mathbf{x}_t ; \sqrt{1-\beta_t}\,\mathbf{x}_{t-1}, \beta_t \mathbf{I}\big)
$$

- $\mathbf{x}_0$ : original data (e.g., an image).  
- $\mathbf{x}_t$ : noisy version at step $t$.  
- $\beta_t \in (0,1)$ : small variance schedule (how much noise each step adds).  
- $\mathcal{N}(\mu,\Sigma)$ : Gaussian distribution with mean $\mu$ and covariance $\Sigma$.

Because the process is linear, we can write the closed‑form distribution after $t$ steps:

$$
q(\mathbf{x}_t \mid \mathbf{x}_0) = \mathcal{N}\big(\mathbf{x}_t ; \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0,\; (1-\bar{\alpha}_t)\mathbf{I}\big)
$$

where $\alpha_t = 1-\beta_t$ and $\bar{\alpha}_t = \prod_{s=1}^{t}\alpha_s$.

The reverse process is modeled as:

$$
p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t) = \mathcal{N}\big(\mathbf{x}_{t-1} ; \mu_\theta(\mathbf{x}_t, t), \sigma_t^2 \mathbf{I}\big)
$$

- $\mu_\theta$ is predicted by a neural network with parameters $\theta$.  
- $\sigma_t$ is usually a known constant derived from $\beta_t$.

Training objective (simplified) is the mean‑squared error between the true noise $\epsilon$ and the network’s prediction $\epsilon_\theta$:

$$
\mathcal{L}_{\text{simple}} = \mathbb{E}_{\mathbf{x}_0,\epsilon,t}\Big[\big\|\epsilon - \epsilon_\theta\big(\sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\epsilon,\; t\big)\big\|^2\Big]
$$

- $\epsilon \sim \mathcal{N}(0,\mathbf{I})$ is the noise added at step $t$.

---

## Code
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# tiny UNet‑like network that predicts noise
class SimpleDiffusion(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, 128)
        self.fc2 = nn.Linear(128, dim)

    def forward(self, x, t):
        # embed timestep t (here we just scale it)
        t_emb = t.float().unsqueeze(1) / 1000.0
        h = torch.cat([x, t_emb.expand_as(x)], dim=1)
        h = F.relu(self.fc1(h))
        return self.fc2(h)          # predicts epsilon

# hyper‑parameters
T = 200                     # diffusion steps
beta = torch.linspace(1e-4, 0.02, T)   # noise schedule
alpha = 1 - beta
alpha_bar = torch.cumprod(alpha, dim=0)

model = SimpleDiffusion(dim=28*28)    # MNIST‑size images flattened
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# one training step (single batch `imgs` of shape [B, 784])
def train_step(imgs):
    B = imgs.size(0)
    t = torch.randint(0, T, (B,))                # random timestep per sample
    eps = torch.randn_like(imgs)                 # true noise
    sqrt_alpha_bar = torch.sqrt(alpha_bar[t])    # √ᾱ_t
    sqrt_one_minus = torch.sqrt(1 - alpha_bar[t])# √(1-ᾱ_t)

    # forward noising: x_t = √ᾱ_t x_0 + √(1-ᾱ_t) ε
    x_t = sqrt_alpha_bar.unsqueeze(1) * imgs + sqrt_one_minus.unsqueeze(1) * eps

    pred = model(x_t, t)                         # predict ε
    loss = F.mse_loss(pred, eps)                 # simple loss
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()
```
**Explanation line‑by‑line**

1. Import PyTorch utilities.  
2. Define a tiny network that takes a flattened image and a timestep, outputs a noise estimate.  
3. `T` is the number of diffusion steps; `beta` is a linear schedule of noise variances.  
4. Compute cumulative products `alpha_bar` needed for the closed‑form forward equation.  
5. In `train_step`, sample a random timestep `t` for each image in the batch.  
6. Sample Gaussian noise `eps`.  
7. Compute the scaling factors $\sqrt{\bar{\alpha}_t}$ and $\sqrt{1-\bar{\alpha}_t}$.  
8. Build the noisy image `x_t` using the forward formula.  
9. Feed `x_t` and `t` to the network to predict the noise.  
10. Compute mean‑squared error between predicted and true noise, back‑propagate, and update.

Running this loop over many epochs will train the model to denoise; sampling is done by starting from random noise and applying the reverse steps (omitted for brevity).

---

## Common mistakes
| Mistake | Why it hurts | Fix |
|---------|--------------|-----|
| Using a **too large** $\beta_t$ early in the schedule | Noise overwhelms the signal, making learning unstable | Start with very small $\beta$ (e.g., $1e-4$) and increase slowly |
| Ignoring **timestep embedding** | The network cannot distinguish which step it is at, leading to poor denoising | Add sinusoidal or learned embeddings for $t$ |
| Forgetting to **clip** generated images to valid pixel range | Outputs may have values outside $[0,1]$, causing visual artifacts | Apply `torch.clamp(img, 0, 1)` after each reverse step |
| Training on **tiny batches** only | Gradient estimates become noisy, slowing convergence | Use batch size ≥ 64 (or accumulate gradients) |

---

## Key takeaways
- Diffusion models turn generation into a **denoising problem**.  
- The forward process is a fixed Gaussian noise schedule; the reverse process is learned.  
- Training reduces to predicting the added noise, a simple MSE loss.  
- With enough steps and a good network, the reverse chain can produce high‑fidelity samples.  
- Implementation is straightforward in PyTorch: sample noise, apply the forward formula, train a network to predict that noise.

---

## Practice
1. **Modify the schedule**: Change `beta` to a cosine schedule (see the paper) and observe how training loss changes.  
2. **Add a sinusoidal timestep embedding** (as in the original DDPM) and compare performance with the simple scaling used above.  
3. **Implement the sampling loop**: Starting from `torch.randn(1, 784)`, iteratively apply the reverse step using the trained model to generate a digit image; display it with `matplotlib`.