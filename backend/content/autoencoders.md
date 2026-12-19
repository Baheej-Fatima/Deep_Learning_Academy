## Learning objectives
- Understand what an autoencoder is and why it is useful.  
- Describe the three main parts: encoder, bottleneck (latent space), and decoder.  
- See a concrete real‑world use case.  
- Follow the basic mathematics behind reconstruction loss.  
- Build a tiny autoencoder in Python and interpret each line.  
- Recognize common pitfalls when training autoencoders.  
- Be ready to experiment with your own data.

---

## Introduction  
An **autoencoder** is a type of neural network that learns to copy its input to its output.  
Instead of memorising the data, it is forced to pass the information through a narrow “bottleneck”.  
The network therefore discovers a compact representation (called the *latent code*) that captures the most important features of the data.  
Because the model is trained without any labels, autoencoders belong to **unsupervised learning**.

---

## Detailed explanation  
1. **Encoder** – a series of layers that shrink the input dimension step‑by‑step, ending in the bottleneck.  
2. **Bottleneck (latent space)** – the smallest layer; its size determines how much compression occurs.  
3. **Decoder** – mirrors the encoder, expanding the latent code back to the original dimension.  

During training the network receives an input vector **x**, produces a reconstruction **\(\hat{x}\)**, and is penalised for differences between them.  
If the bottleneck is too large, the network can simply copy the input (no learning).  
If it is too small, the model must discard irrelevant details and keep only the most salient patterns.

---

## Real‑life example  
**Industrial sensor monitoring**: A factory has dozens of temperature, vibration, and pressure sensors on each machine, producing a high‑dimensional vector every second.  
An autoencoder trained on *normal* operating data learns a compact latent code that represents the typical state of a healthy machine.  
When a sensor fails or a fault appears, the reconstruction error spikes because the model cannot faithfully reproduce the abnormal pattern.  
Maintenance engineers can set a threshold on the error and receive an early warning before a costly breakdown occurs.

---

## Math  
The goal is to minimise a **reconstruction loss**.  
For continuous data we often use Mean Squared Error (MSE):

$$
\mathcal{L}_{\text{MSE}}(x, \hat{x}) = \frac{1}{d}\sum_{i=1}^{d} (x_i - \hat{x}_i)^2
$$

- \(x \in \mathbb{R}^d\) : original input vector of dimension \(d\).  
- \(\hat{x} = f_{\text{decoder}}(f_{\text{encoder}}(x))\) : reconstructed output.  
- The encoder function \(f_{\text{encoder}}\) maps \(x\) to the latent vector \(z\).  
- The decoder function \(f_{\text{decoder}}\) maps \(z\) back to \(\hat{x}\).  

Training adjusts all weights \(\theta\) to minimise \(\mathcal{L}\) over the dataset:

$$
\theta^{*} = \arg\min_{\theta}\; \frac{1}{N}\sum_{n=1}^{N} \mathcal{L}(x^{(n)}, \hat{x}^{(n)})
$$

where \(N\) is the number of training examples.

---

## Code  
Below is a minimal autoencoder built with **Keras** (TensorFlow backend). It works on the classic MNIST digit images.

```python
import numpy as np
from tensorflow.keras import layers, models, datasets

# 1. Load and normalise data -------------------------------------------------
(x_train, _), (x_test, _) = datasets.mnist.load_data()
x_train = x_train.astype('float32') / 255.0          # scale to [0,1]
x_test  = x_test.astype('float32') / 255.0
x_train = x_train.reshape(-1, 28*28)                # flatten to vectors
x_test  = x_test.reshape(-1, 28*28)

# 2. Build the model --------------------------------------------------------
input_dim = 28 * 28
latent_dim = 32                                     # size of bottleneck

# Encoder
inputs = layers.Input(shape=(input_dim,))
encoded = layers.Dense(128, activation='relu')(inputs)
encoded = layers.Dense(latent_dim, activation='relu')(encoded)

# Decoder
decoded = layers.Dense(128, activation='relu')(encoded)
decoded = layers.Dense(input_dim, activation='sigmoid')(decoded)

# Autoencoder model
autoencoder = models.Model(inputs, decoded)
autoencoder.compile(optimizer='adam', loss='mse')   # minimise MSE

# 3. Train ------------------------------------------------------------------
autoencoder.fit(x_train, x_train,
                epochs=10,
                batch_size=256,
                shuffle=True,
                validation_data=(x_test, x_test))

# 4. Test reconstruction ----------------------------------------------------
reconstructed = autoencoder.predict(x_test[:5])
print("Original shape:", x_test[:5].shape)
print("Reconstructed shape:", reconstructed.shape)
```

**Line‑by‑line explanation**

1. **Import** necessary modules.  
2. **Load MNIST**, ignore labels (`_`) because we don’t need them.  
3. **Normalise** pixel values to the range \([0,1]\).  
4. **Flatten** each 28×28 image to a 784‑dimensional vector.  
5-7. Define the **encoder**: two dense layers that shrink to `latent_dim = 32`.  
8-10. Define the **decoder**: two dense layers that expand back to the original size.  
11. Assemble the full **autoencoder** model linking input → decoder output.  
12. Compile with the **Adam** optimiser and **MSE** loss (our reconstruction loss).  
13-17. **Fit** the model: the target is the same as the input (`x_train`).  
18-20. Use the trained model to **reconstruct** a few test images and print shapes to verify.

---

## Common mistakes  
| Mistake | Why it hurts | Fix |
|---------|--------------|-----|
| Bottleneck too large | Model just copies input → no useful features learned. | Reduce latent dimension gradually and monitor reconstruction error. |
| No data normalisation | Large input values cause unstable gradients. | Scale inputs to \([0,1]\) or zero‑mean/unit‑variance. |
| Using classification loss (e.g., cross‑entropy) on continuous data | Loss does not reflect pixel‑wise differences. | Use MSE for real‑valued data, binary cross‑entropy for binary images. |
| Forgetting to shuffle data each epoch | Model may overfit to the order of samples. | Set `shuffle=True` in `fit`. |
| Training too few epochs | Under‑fitting, high reconstruction error. | Watch validation loss; stop when it plateaus. |

---

## Key takeaways  
- An autoencoder learns a **compressed representation** by reconstructing its own input.  
- The **bottleneck size** controls the trade‑off between compression and reconstruction quality.  
- Training uses a simple **reconstruction loss** (often MSE).  
- Autoencoders are powerful for **anomaly detection**, **denoising**, and **dimensionality reduction**.  
- A tiny Keras model can be built and trained in under a minute on MNIST.

---

## Practice  
1. **Change the bottleneck**: modify `latent_dim` to 8, 16, 64 and plot the validation loss. What trend do you see?  
2. **Add noise**: before training, add Gaussian noise (`x_noisy = x + 0.2*np.random.randn(*x.shape)`) and train the same network to reconstruct the *clean* images. This is a *denoising autoencoder*. Evaluate the visual quality.  
3. **Anomaly detection**: train an autoencoder on the MNIST digits 0‑4 only. Then compute reconstruction error on digits 5‑9. Which digits produce the highest error? Explain why this works.