## Learning objectives
- Understand what a **tensor** is and why it is the core data structure in PyTorch.  
- Learn how to create, inspect, and manipulate tensors.  
- See how tensors map to real‑world data (e.g., images).  
- Write a tiny PyTorch program that performs a simple arithmetic operation on tensors.  
- Identify common pitfalls when working with tensors.

## Introduction
In deep learning we constantly move large amounts of numeric data—pixel values, audio samples, word embeddings—through many mathematical operations. PyTorch stores this data in **tensors**, which you can think of as generalized matrices that work on CPUs and GPUs alike. If you have used NumPy arrays before, a PyTorch tensor feels very similar, but it adds the ability to run on a GPU and to track gradients for learning.

## Detailed explanation
A tensor is a multi‑dimensional array:

| Dimension | Name          | Example size |
|-----------|---------------|--------------|
| 0‑D       | Scalar        | `()`         |
| 1‑D       | Vector        | `(5,)`       |
| 2‑D       | Matrix        | `(3, 4)`     |
| 3‑D+      | Higher‑order  | `(2, 3, 4)`  |

The **shape** tells you how many elements lie along each axis.  
Every element is a number of a specific **dtype** (e.g., `float32`, `int64`).  
Tensors live on a **device**: either `cpu` or `cuda` (GPU).  

Key operations:
- **Creation**: `torch.tensor`, `torch.zeros`, `torch.randn`, etc.  
- **Indexing**: similar to NumPy (`t[0]`, `t[:, 1]`).  
- **Arithmetic**: `+`, `-`, `*`, `@` (matrix multiplication).  
- **Device transfer**: `t.to('cuda')` moves data to the GPU.  

## Real-life example
Imagine a smartphone app that classifies photos of plants. Each photo is a 3‑channel (RGB) image of size 224 × 224 pixels. The raw pixel data can be stored as a tensor of shape **(3, 224, 224)**. The model receives a *batch* of 32 such images at once, so the input tensor becomes **(32, 3, 224, 224)**. All the convolutional layers in the network operate on this tensor, performing millions of arithmetic operations in parallel—something only a tensor on a GPU can do efficiently.

## Math
When we add two tensors of the same shape, the operation is element‑wise:

$$
\mathbf{C}_{i,j,\dots} = \mathbf{A}_{i,j,\dots} + \mathbf{B}_{i,j,\dots}
$$

- $\mathbf{A}, \mathbf{B}, \mathbf{C}$ are tensors.  
- $i, j, \dots$ index each dimension.  

For matrix multiplication (2‑D tensors) we use:

$$
\mathbf{C}_{i,k} = \sum_{j} \mathbf{A}_{i,j} \, \mathbf{B}_{j,k}
$$

PyTorch implements this with the `@` operator or `torch.matmul`.

## Code
```python
import torch                     # 1️⃣ import the PyTorch library

# 2️⃣ Create two 2‑D tensors (matrices) filled with random numbers
A = torch.randn(2, 3)            # shape: (2, 3)
B = torch.randn(3, 2)            # shape: (3, 2)

# 3️⃣ Perform matrix multiplication
C = A @ B                        # result shape: (2, 2)

# 4️⃣ Move the result to GPU if available
if torch.cuda.is_available():
    C = C.to('cuda')             # now C lives on the GPU

print("A:", A)
print("B:", B)
print("C = A @ B:", C)
```
**Explanation line by line**

1. Import the core PyTorch module.  
2. `torch.randn` creates a tensor with values drawn from a standard normal distribution; the arguments are the dimensions.  
3. The `@` operator performs matrix multiplication (`torch.matmul`).  
4. `torch.cuda.is_available()` checks for a GPU; `to('cuda')` transfers the tensor.  
5. `print` displays the tensors so you can verify the shapes and values.

## Common mistakes
| Mistake | Why it happens | How to fix it |
|---------|----------------|---------------|
| Mismatched shapes for arithmetic | Trying to add tensors of different shapes | Use `.reshape`, `.unsqueeze`, or broadcasting rules |
| Forgetting to move data to the same device | `tensor.to('cpu')` vs `tensor.to('cuda')` | Ensure all tensors in an operation share the same `.device` |
| Using Python lists instead of tensors | Lists don’t support GPU acceleration | Convert with `torch.tensor(my_list)` |
| Assuming gradients are computed automatically | Only tensors with `requires_grad=True` track gradients | Set `tensor.requires_grad_()` when needed |

## Key takeaways
- A **tensor** is a multi‑dimensional array with a shape, dtype, and device.  
- PyTorch tensors behave like NumPy arrays but can run on GPUs and support autograd.  
- Always check **shape** and **device** before performing operations.  
- Simple arithmetic follows familiar element‑wise rules; matrix multiplication uses `@`.  

## Practice
1. **Create a tensor** of shape `(4, 5)` filled with zeros, then change the element at row 2, column 3 to `7`. Print the result.  
2. **Generate two random tensors** of shape `(3, 3)`. Compute their element‑wise product and their matrix product. Verify that the shapes of both results are `(3, 3)`.  
3. **Load a small image** using `torchvision.transforms.ToTensor()` (you can use any PNG/JPEG). Print the tensor’s shape and the value of the first pixel in the red channel.  

*Try to solve these without looking at the solution; then run your code to see if it works!*