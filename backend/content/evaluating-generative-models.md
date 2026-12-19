## Learning objectives
- Understand why evaluating generative models is different from evaluating discriminative models.  
- Learn the most common quantitative metrics: log‑likelihood, Inception Score, Fréchet Inception Distance, and Precision‑Recall for distributions.  
- Be able to compute a simple metric (log‑likelihood) in Python.  
- Recognize pitfalls and common mistakes when reporting results.  

## Introduction
When you train a model that **generates** data (images, text, music), you cannot simply check “accuracy” because there is no single correct answer.  
Instead we ask questions like:

1. **How realistic** are the samples?  
2. **How diverse** are they compared to the true data distribution?  
3. **How well does the model capture the underlying probability distribution?**  

Answering these questions requires special evaluation tools, which we will explore in this lesson.

## Detailed explanation
### 1. Likelihood‑based metrics  
If a model defines an explicit probability density $p_\theta(x)$ (e.g., a Variational Auto‑Encoder), we can compute the **log‑likelihood** of a test set:
$$
\mathcal{L} = \frac{1}{N}\sum_{i=1}^{N}\log p_\theta(x_i)
$$
Higher $\mathcal{L}$ means the model assigns more probability to real data.

### 2. Sample‑quality metrics (no explicit density)  
GANs and diffusion models generate samples without a tractable $p_\theta(x)$. Researchers therefore use **proxy** metrics:

- **Inception Score (IS)**: measures how confidently a pretrained classifier (usually Inception‑v3) predicts class labels for generated images and how diverse those predictions are.  
- **Fréchet Inception Distance (FID)**: compares the mean and covariance of feature embeddings of real vs. generated images, assuming a Gaussian distribution in feature space.  
- **Precision‑Recall for distributions**: treats generated samples as a set and measures how many fall inside the support of real data (precision) and how much of the real support is covered (recall).

All these metrics aim to capture *quality* (realism) and *diversity* (coverage).

## Real‑life example
Imagine a fashion retailer that wants an AI to **create new clothing designs**.  
- **Quality**: The generated dresses must look realistic enough that a human designer would consider them for production.  
- **Diversity**: The AI should not keep producing the same red dress; it must explore many styles, colors, and cuts.

The retailer could compute FID between real catalog images and AI‑generated images. A low FID (e.g., < 30) would indicate that the AI’s designs are both realistic and varied enough to be useful.

## Math
### Log‑likelihood for a Gaussian decoder
Suppose a VAE decoder outputs a mean $\mu_\theta(z)$ and a fixed variance $\sigma^2$. The likelihood of a data point $x$ given latent $z$ is:
$$
p_\theta(x|z) = \frac{1}{(2\pi\sigma^2)^{D/2}}
\exp\!\left(-\frac{\|x-\mu_\theta(z)\|^2}{2\sigma^2}\right)
$$
Taking the log and averaging over the test set yields the metric shown earlier.  
- $D$: dimensionality of $x$ (e.g., number of pixels).  
- $\|\cdot\|$: Euclidean norm.  

### FID formula
Given feature vectors $f_{\text{real}} \sim \mathcal{N}(\mu_r, \Sigma_r)$ and $f_{\text{gen}} \sim \mathcal{N}(\mu_g, \Sigma_g)$:
$$
\text{FID} = \|\mu_r - \mu_g\|^2 + \operatorname{Tr}\!\left(\Sigma_r + \Sigma_g - 2(\Sigma_r\Sigma_g)^{1/2}\right)
$$
- $\operatorname{Tr}$: trace of a matrix.  
- $(\Sigma_r\Sigma_g)^{1/2}$: matrix square root.

## Code
Below is a minimal example that computes **average log‑likelihood** for a simple Gaussian decoder on MNIST using PyTorch.

```python
import torch
import torch.nn as nn
from torchvision import datasets, transforms

# 1️⃣ Load MNIST (flattened to vectors of size 784)
loader = torch.utils.data.DataLoader(
    datasets.MNIST(root='.', train=False, download=True,
                   transform=transforms.ToTensor()),
    batch_size=128, shuffle=False)

# 2️⃣ Simple decoder: linear layer that predicts mean μ
class Decoder(nn.Module):
    def __init__(self, latent_dim=20, out_dim=784):
        super().__init__()
        self.fc = nn.Linear(latent_dim, out_dim)

    def forward(self, z):
        return self.fc(z)          # μθ(z)

decoder = Decoder()
# Assume the decoder is already trained; here we use random weights for demo.

# 3️⃣ Fixed variance σ² (chosen arbitrarily)
sigma2 = 0.1

def log_likelihood(x, mu):
    """Compute log p(x|z) for isotropic Gaussian."""
    # x, mu: [batch, dim]
    diff = x - mu
    # element‑wise squared error summed over dimensions
    sq_error = (diff ** 2).sum(dim=1)
    D = x.size(1)
    const = -0.5 * D * torch.log(2 * torch.pi * sigma2)
    return const - 0.5 * sq_error / sigma2   # shape: [batch]

# 4️⃣ Evaluate on test set
total_ll = 0.0
N = 0
for img, _ in loader:
    img = img.view(img.size(0), -1)          # flatten
    # Sample a random latent vector (just for illustration)
    z = torch.randn(img.size(0), 20)
    mu = decoder(z)                          # predicted mean
    ll = log_likelihood(img, mu)             # per‑sample log‑likelihood
    total_ll += ll.sum().item()
    N += img.size(0)

average_ll = total_ll / N
print(f'Average log‑likelihood: {average_ll:.4f}')
```

**Line‑by‑line explanation**

1. Import PyTorch and MNIST dataset.  
2. Create a data loader for the test split.  
3. Define a tiny decoder that maps a latent vector `z` to a mean image `μ`.  
4. Set a fixed variance `σ²`.  
5. `log_likelihood` implements the Gaussian log‑density formula.  
6. Loop over the test set, sample a random latent `z` (in practice you would use the encoder), compute `μ`, and accumulate log‑likelihoods.  
7. Finally, print the average log‑likelihood.

## Common mistakes
| Mistake | Why it hurts | How to avoid |
|---------|--------------|--------------|
| Reporting only **IS** without checking diversity | IS can be high even if the model collapses to a few modes. | Complement IS with FID or Precision‑Recall. |
| Using the **same training data** for both real and generated statistics | Inflates similarity, gives unrealistically low FID. | Always keep a held‑out test set for evaluation. |
| Ignoring **scale of pixel values** when computing FID | Feature extractor expects inputs in \[0,1\] or \[−1,1\]; wrong scaling changes embeddings. | Follow the preprocessing of the pretrained network (e.g., Inception). |
| Assuming a higher log‑likelihood always means better samples | Likelihood can be high for blurry images (e.g., VAEs). | Combine likelihood with perceptual metrics. |

## Key takeaways
- Generative evaluation balances **realism** and **diversity**; no single metric suffices.  
- **Likelihood‑based** metrics work for models with explicit densities; **proxy** metrics (IS, FID, PR) are used for implicit models.  
- Always evaluate on a **separate test set** and report multiple metrics.  
- Understanding the math behind each metric helps you interpret results correctly.

## Practice
1. **Log‑likelihood computation**: Using the code above, replace the random latent `z` with the mean of a trained encoder (you can train a tiny VAE on MNIST). Compute the new average log‑likelihood and compare it to the random‑latent baseline.  

2. **FID calculation**: Install `torchvision` and `scipy`, load a pretrained Inception‑v3 model, extract features for 500 real CIFAR‑10 images and 500 images generated by a simple GAN. Compute the FID using the formula provided.  

3. **Metric critique**: Write a short paragraph (≈150 words) explaining a scenario where Inception Score would be misleading, and suggest which additional metric you would report to fix the issue.