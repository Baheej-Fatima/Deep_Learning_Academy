## Learning objectives
- Understand what **object detection** is and how it differs from image classification.  
- Learn the basic pipeline of a modern object detector (region proposal → classification & bounding‑box regression).  
- See a concrete real‑world use case.  
- Grasp the simple math behind bounding‑box regression.  
- Run a minimal PyTorch detector on a single image.  
- Recognize common pitfalls and how to avoid them.  

## Introduction
In image classification we answer “*what* is in the picture?” (e.g., *cat*).  
Object detection asks **both** “*what* is in the picture **and** *where* it is”.  
The output is a set of **bounding boxes** (rectangles) together with class labels and confidence scores.

## Detailed explanation
A typical detector works in two stages:

1. **Region proposal** – generate candidate boxes that might contain objects.  
   Classic methods: Selective Search, EdgeBoxes. Modern detectors (e.g., Faster R-CNN) learn this step with a tiny network called the **Region Proposal Network (RPN)**.

2. **Box refinement & classification** – for each candidate, predict:
   - the object class (cat, car, …)  
   - a refined bounding box (more accurate coordinates)  
   - a confidence score (how sure the model is)

Two families exist:

| Family | Example | Speed vs. Accuracy |
|--------|---------|--------------------|
| Two‑stage | Faster R-CNN | High accuracy, slower |
| One‑stage | YOLO, SSD | Real‑time, slightly lower accuracy |

Both share a **backbone** (e.g., ResNet) that extracts visual features from the whole image.

## Real-life example
Imagine a **smart retail shelf** that monitors product placement. A camera looks at the shelf, and an object detector identifies each product (cereal box, soda can) and draws a box around it. The system can instantly tell if a product is out of stock or misplaced, enabling automatic re‑stock alerts. This concrete scenario shows why we need both *what* (product type) and *where* (its exact location).

## Math
The detector predicts a bounding box as four numbers: $(x, y, w, h)$ where  
- $(x, y)$ = centre of the box (pixel coordinates)  
- $w$ = width, $h$ = height  

During training we have a **ground‑truth** box $(x^{*}, y^{*}, w^{*}, h^{*})$.  
The loss for box regression is usually the **smooth L1 loss** applied to the offsets:

$$
\Delta x = \frac{x - x^{*}}{w^{*}}, \quad
\Delta y = \frac{y - y^{*}}{h^{*}}, \quad
\Delta w = \log\!\left(\frac{w}{w^{*}}\right), \quad
\Delta h = \log\!\left(\frac{h}{h^{*}}\right)
$$

The network learns to predict $(\Delta x, \Delta y, \Delta w, \Delta h)$.  
Intuitively, we tell the model how much to shift and scale the proposal to match the true box.

## Code
Below is a tiny, runnable PyTorch example that loads a pre‑trained **Faster R-CNN** model and runs it on a single image.

```python
import torch                # PyTorch core
import torchvision          # Model zoo & transforms
from PIL import Image       # Image loading
import matplotlib.pyplot as plt

# 1️⃣ Load a pre‑trained Faster R-CNN (trained on COCO)
model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
model.eval()                # Set to evaluation mode (no gradients)

# 2️⃣ Open an image and convert to tensor (C×H×W, values 0‑1)
img = Image.open('sample.jpg').convert('RGB')
transform = torchvision.transforms.ToTensor()
tensor = transform(img)     # shape: [3, H, W]

# 3️⃣ Run the model (expects a list of images)
with torch.no_grad():       # No need to compute gradients
    predictions = model([tensor])[0]   # Get first (and only) result

# 4️⃣ Visualise the top‑2 detections
fig, ax = plt.subplots(1)
ax.imshow(img)

for i in range(2):          # Show two highest‑score boxes
    box = predictions['boxes'][i].cpu().numpy()   # [x1, y1, x2, y2]
    score = predictions['scores'][i].item()
    label = predictions['labels'][i].item()
    # Draw rectangle
    rect = plt.Rectangle((box[0], box[1]), box[2]-box[0],
                         box[3]-box[1], linewidth=2,
                         edgecolor='red', facecolor='none')
    ax.add_patch(rect)
    ax.text(box[0], box[1]-5, f'{label}:{score:.2f}',
            color='yellow', fontsize=8, backgroundcolor='black')
plt.show()
```

**Explanation line‑by‑line**

1. Import required libraries.  
2. Load a Faster R-CNN model pre‑trained on the COCO dataset.  
3. Switch the model to evaluation mode (`model.eval()`).  
4. Open an image with Pillow and convert it to an RGB tensor.  
5. `ToTensor()` scales pixel values to `[0,1]` and changes shape to `[C, H, W]`.  
6. The model expects a *list* of images, so we wrap `tensor` in `[]`.  
7. `torch.no_grad()` disables gradient computation for speed.  
8. The model returns a dict containing `'boxes'`, `'scores'`, and `'labels'`.  
9. We plot the original image and overlay the two highest‑confidence boxes.

## Common mistakes
| Mistake | Why it hurts | Fix |
|---------|--------------|-----|
| Forgetting `model.eval()` | BatchNorm/Dropout behave as during training → wrong predictions | Call `model.eval()` before inference |
| Using the raw image (uint8) instead of a normalized tensor | Model was trained on float tensors in `[0,1]` | Convert with `ToTensor()` or divide by 255 |
| Ignoring the confidence threshold | Low‑score boxes clutter the output | Filter with `scores > 0.5` (or another value) |
| Assuming a single output per image | Detectors return *many* boxes; you must iterate | Loop over `predictions['boxes']` |

## Key takeaways
- Object detection = classification **plus** localisation.  
- Modern detectors consist of a backbone, a region proposal (or dense grid), and heads for class & box regression.  
- Bounding‑box regression learns simple offsets; the math is lightweight.  
- Pre‑trained models (PyTorch, TensorFlow) let you run detection with a few lines of code.  
- Always set the model to eval mode and filter low‑confidence boxes.

## Practice
1. **Load a different image** (e.g., a street scene) and modify the code to display only detections with a confidence > 0.7.  
2. **Compute IoU** (intersection‑over‑union) between two boxes manually and verify it matches the PyTorch utility `torchvision.ops.box_iou`.  
3. **Change the backbone**: replace `fasterrcnn_resnet50_fpn` with `fasterrcnn_mobilenet_v3_large_fpn` and observe the speed/accuracy trade‑off on your machine.