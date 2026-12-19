## Learning objectives
- Understand the basic idea of a Generative Adversarial Network (GAN).  
- Identify the two components: **Generator** and **Discriminator**.  
- Grasp how the two networks train against each other.  
- See a concrete real‑world use case.  
- Follow the core loss formulas and a tiny PyTorch implementation.  
- Recognize common pitfalls and how to avoid them.  

---

## Introduction
A GAN is a clever game between two neural networks. One network (**Generator**) tries to create data that looks real (e.g., fake images). The other (**Discriminator**) tries to tell real data apart from the generator’s fakes. Over many rounds they improve: the generator gets better at “faking,” and the discriminator gets sharper at spotting fakes. When training finishes, the generator can produce realistic samples even though it never saw the exact target during inference.

---

## Detailed explanation
1. **Start with real data** – e.g., a set of photos of handwritten digits.  
2. **Generator (G)** receives random noise **z** (a vector sampled from a simple distribution, usually uniform or Gaussian). It transforms **z** into a synthetic image **G(z)**.  
3. **Discriminator (D)** receives either a real image **x** or a generated image **G(z)** and outputs a probability **D(x)** that the input is real.  
4. **Training loop**  
   - **Step A:** Freeze **G**, train **D** to maximize the probability of correctly labeling real vs. fake images.  
   - **Step B:** Freeze **D**, train **G** to maximize the probability that **D** classifies its output as real.  
5. The two objectives are opposite, so the system is a **min‑max game**.  

---

## Real-life example
*Imagine a fashion retailer that wants to preview new clothing designs before they are manufactured.*  
- The **generator** creates images of shirts, dresses, etc., from random style codes.  
- The **discriminator** has been trained on photos of existing clothing and learns what a “real” garment looks like.  
- After training, the generator can propose plausible new designs that look like they belong to the brand, helping designers explore ideas quickly without sewing a single prototype.

---

## Math
The original GAN paper formulates the objective as a two‑player minimax problem:

$$
\min_{G}\max_{D}\; V(D,G)=
\mathbb{E}_{x\sim p_{\text{data}}}[\log D(x)] +
\mathbb{E}_{z\sim p_{z}}[\log (1 - D(G(z)))]
$$

- $x$ : a real data sample (e.g., a real image).  
- $p_{\text{data}}$ : the distribution of real data.  
- $z$ : random noise vector drawn from a simple prior $p_{z}$ (e.g., $\mathcal{N}(0, I)$).  
- $G(z)$ : generator’s synthetic sample.  
- $D(\cdot)$ : discriminator’s estimate of “realness” (output in $[0,1]$).  

In practice we replace the second term with $\log D(G(z))$ (the **non‑saturating** loss) to give stronger gradients to the generator:

$$
L_G = -\mathbb{E}_{z\sim p_{z}}[\log D(G(z))]
$$

The discriminator loss is:

$$
L_D = -\mathbb{E}_{x\sim p_{\text{data}}}[\log D(x)] -
\mathbb{E}_{z\sim p_{z}}[\log (1 - D(G(z)))]
$$

Both expectations are approximated by averaging over mini‑batches.

---

## Code
Below is a minimal, runnable PyTorch example that trains a GAN on the MNIST digit dataset. It is deliberately tiny so you can see every step.

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms

# ---------- 1. Hyper‑parameters ----------
batch_size = 64
z_dim = 64          # size of random noise vector
lr = 0.0002
epochs = 2          # keep it short for demo

# ---------- 2. Data loader ----------
loader = torch.utils.data.DataLoader(
    datasets.MNIST('.', train=True, download=True,
                   transform=transforms.ToTensor()),
    batch_size=batch_size, shuffle=True)

# ---------- 3. Generator ----------
class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 28*28),
            nn.Tanh()                     # output in [-1,1]
        )
    def forward(self, z):
        return self.net(z).view(-1, 1, 28, 28)

# ---------- 4. Discriminator ----------
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28*28, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 1),
            nn.Sigmoid()                  # probability of being real
        )
    def forward(self, x):
        return self.net(x)

G = Generator()
D = Discriminator()

# ---------- 5. Optimizers ----------
opt_G = optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
opt_D = optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))

# ---------- 6. Loss ----------
criterion = nn.BCELoss()

# ---------- 7. Training loop ----------
for epoch in range(epochs):
    for real, _ in loader:
        real = real * 2 - 1               # scale to [-1,1] for Tanh
        batch = real.size(0)

        # ----- Train Discriminator -----
        z = torch.randn(batch, z_dim)     # random noise
        fake = G(z).detach()              # detach: don't backprop to G yet
        real_labels = torch.ones(batch, 1)
        fake_labels = torch.zeros(batch, 1)

        D_loss_real = criterion(D(real), real_labels)
        D_loss_fake = criterion(D(fake), fake_labels)
        D_loss = D_loss_real + D_loss_fake

        opt_D.zero_grad()
        D_loss.backward()
        opt_D.step()

        # ----- Train Generator -----
        z = torch.randn(batch, z_dim)
        gen = G(z)
        G_loss = criterion(D(gen), real_labels)   # want D(gen)≈1

        opt_G.zero_grad()
        G_loss.backward()
        opt_G.step()

    print(f'Epoch {epoch+1}/{epochs} | D loss: {D_loss.item():.4f} | G loss: {G_loss.item():.4f}')
```

**Line‑by‑line notes**

1. Import PyTorch and MNIST utilities.  
2. Set batch size, noise dimension `z_dim`, learning rate, and epochs.  
3. Load MNIST images and convert them to tensors.  
4. `Generator` maps a noise vector → 28×28 image using two linear layers and a `Tanh` activation (outputs in [-1,1]).  
5. `Discriminator` flattens the image, passes it through two linear layers, and outputs a probability with `Sigmoid`.  
6. Adam optimizers for both networks (common choice).  
7. Binary cross‑entropy loss (`BCELoss`) matches the GAN objective.  
8. In each batch we first update **D** on real and fake images, then update **G** to fool **D**.  
9. `detach()` stops gradients from flowing back into the generator during the discriminator step.  

Running this script prints loss values and, after a few epochs, the generator starts producing digit‑like blobs.

---

## Common mistakes
| Mistake | Why it hurts | Fix |
|---------|--------------|-----|
| Using **Sigmoid** on generator output without scaling data to [-1,1] | Mismatch between activation range and target distribution | Scale real images to the same range (`x*2-1`). |
| Updating **G** and **D** with the same batch size but forgetting to `detach()` generator output when training **D** | Gradients flow into both nets, breaking the min‑max game | Call `.detach()` on `G(z)` before feeding to **D**. |
| Using the *saturating* loss `log(1‑D(G(z)))` for the generator | Early training gives near‑zero gradients, generator stalls | Use the non‑saturating loss `-log(D(G(z)))`. |
| Forgetting to set `betas=(0.5, 0.999)` in Adam | Adam can become too aggressive, causing mode collapse | Use the recommended betas for GANs. |

---

## Key takeaways
- A GAN consists of two networks locked in a competitive game.  
- The generator learns to map random noise to realistic data; the discriminator learns to distinguish real from fake.  
- Training alternates between the two, using simple binary‑cross‑entropy losses derived from a minimax objective.  
- Small implementation details (data scaling, `detach()`, loss choice) have a huge impact on stability.  

---

## Practice
1. **Modify the architecture**: add one hidden layer to both G and D and observe how the loss curves change.  
2. **Change the dataset**: replace MNIST with the Fashion‑MNIST dataset and generate clothing images. Report any training difficulties you notice.  
3. **Experiment with the loss**: implement the original saturating generator loss (`log(1‑D(G(z)))`). Compare generated samples after 5 epochs with those from the non‑saturating loss. Explain the difference.