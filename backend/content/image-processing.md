## Learning objectives
- Understand what an image is in terms of data (pixels, channels, datatype).  
- Learn basic image processing operations: resizing, cropping, normalization, and color conversion.  
- See how these operations are used in a real‑world computer‑vision pipeline.  
- Be able to write simple Python code with NumPy and OpenCV (or Pillow) to manipulate images.  
- Recognize common pitfalls when handling image data.

## Introduction
In computer vision, every picture you feed to a neural network is just a matrix of numbers. Before a model can learn from these numbers, we often need to **pre‑process** the image: make it the right size, put pixel values in a convenient range, or change its colour space. These steps are called *image processing* and they are the foundation of any vision project.

## Detailed explanation
1. **Pixels and channels** – An image of height *H* and width *W* with *C* colour channels is stored as a 3‑D array of shape *(H, W, C)*.  
   - Grayscale: *C = 1* (single intensity value).  
   - RGB colour: *C = 3* (Red, Green, Blue).  

2. **Data type** – Pixel values are usually 8‑bit unsigned integers (`uint8`) ranging from 0 to 255. Deep‑learning frameworks prefer floating‑point numbers in the range $[0,1]$.

3. **Resizing** – Neural nets expect a fixed input size (e.g., $224 \times 224$). Resizing changes the spatial dimensions while trying to keep visual information.

4. **Cropping** – Cutting out a rectangular region. Useful for data augmentation or focusing on a region of interest.

5. **Normalization** – Scaling pixel values:
   $$\hat{x} = \frac{x - \mu}{\sigma}$$
   where $x$ is the original pixel, $\mu$ is the mean (often 0.5 for $[0,1]$ range) and $\sigma$ is the standard deviation (often $0.5$). This centres the data around zero.

6. **Colour conversion** – Some models work in YCbCr, HSV, or grayscale instead of RGB. Converting is a linear transform applied per pixel.

## Real-life example
Imagine an online clothing store that wants to automatically tag product photos with “shirt”, “dress”, “shoes”, etc. The raw photos come from different photographers: various resolutions, lighting, and backgrounds. Before feeding them to a classification network, the pipeline:

1. **Resizes** every picture to $224 \times 224$ pixels.  
2. **Crops** a central square to remove extra background.  
3. **Normalizes** pixel values to $[0,1]$ and then applies the mean‑std normalization used by the pre‑trained model.  
4. **Converts** the image to RGB (some cameras store in BGR).  

These steps make the data consistent, allowing the model to focus on the clothing item rather than irrelevant variations.

## Math
The only formula we need is the normalization shown above.  
- $x$ – original pixel value (after scaling to $[0,1]$).  
- $\mu$ – dataset‑wide mean (e.g., $0.5$).  
- $\sigma$ – dataset‑wide standard deviation (e.g., $0.5$).  
- $\hat{x}$ – normalized pixel fed to the network.

## Code
```python
import cv2          # OpenCV for image I/O and processing
import numpy as np  # Numerical operations

# 1. Load an image (BGR format by default in OpenCV)
img = cv2.imread('sample.jpg')          # shape: (H, W, 3), dtype: uint8

# 2. Resize to 224x224
img_resized = cv2.resize(img, (224, 224))

# 3. Convert BGR -> RGB (optional, many models expect RGB)
img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)

# 4. Scale to [0, 1] and change to float32
img_float = img_rgb.astype(np.float32) / 255.0

# 5. Normalise with mean=0.5, std=0.5 (per channel)
mean = np.array([0.5, 0.5, 0.5])
std  = np.array([0.5, 0.5, 0.5])
img_norm = (img_float - mean) / std    # broadcasting works per channel

# 6. Add a batch dimension so shape becomes (1, 224, 224, 3)
img_batch = np.expand_dims(img_norm, axis=0)

print('Final shape:', img_batch.shape)  # (1, 224, 224, 3)
```
*Line‑by‑line:*  
1. Import libraries.  
2. `cv2.imread` reads the file as a NumPy array.  
3. `cv2.resize` changes spatial size.  
4. `cv2.cvtColor` swaps colour order.  
5. Convert to float and scale to $[0,1]$.  
6. Subtract mean and divide by std (broadcasted across height/width).  
7. `np.expand_dims` creates the batch axis required by most DL models.

## Common mistakes
- **Skipping colour conversion** – OpenCV loads BGR; feeding BGR to a model trained on RGB gives poor results.  
- **Using integer division** – `img / 255` with integer dtype yields zeros; always cast to float first.  
- **Mismatched normalization values** – Using the wrong mean/std (e.g., ImageNet values vs. your own dataset) hurts performance.  
- **Distorting aspect ratio** – Resizing without preserving the original ratio can stretch objects; consider padding or centre‑crop after resizing.

## Key takeaways
- Images are just numeric tensors; preprocessing makes them *model‑ready*.  
- Resize, crop, colour‑convert, and normalise in a consistent order.  
- Always verify data types and value ranges before feeding to a network.  
- Small mistakes in preprocessing can cause large drops in accuracy.

## Practice
1. **Resize & centre‑crop**: Write a function that takes any image, resizes the shorter side to 256 pixels, then crops a $224 \times 224$ centre patch.  
2. **Grayscale conversion**: Load an RGB image, convert it to grayscale, then normalise it with mean $0.5$ and std $0.5$. What is the new shape?  
3. **Batch preparation**: Given a list of file paths, load each image, apply the preprocessing pipeline above, and stack them into a single NumPy array of shape *(N, 224, 224, 3)* where *N* is the number of images.