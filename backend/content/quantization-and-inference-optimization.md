## Learning objectives
- Understand what **quantization** is and why it matters for model inference.  
- Identify the main types of quantization (post‑training, quantization‑aware training).  
- Learn how quantization reduces memory, latency, and power consumption.  
- See a concrete real‑world scenario where quantization enables deployment.  
- Follow a simple Python example that quantizes a tiny PyTorch model.  
- Recognize common pitfalls and how to avoid them.  

---

## Introduction  
Deep learning models are often trained with 32‑bit floating‑point numbers (FP32). While FP32 gives high precision, it also consumes a lot of memory and requires powerful hardware to run quickly. **Quantization** is the process of converting these high‑precision numbers to lower‑precision formats (e.g., 8‑bit integers). The result is a smaller, faster model that can run on edge devices such as smartphones, micro‑controllers, or low‑cost GPUs.

---

## Detailed explanation  
1. **Why lower precision works** – Neural networks are tolerant to small numerical errors because they learn redundant patterns. Changing a weight from `0.123456` (FP32) to `31` (int8) changes the value, but the overall function often stays almost the same.  

2. **Typical quantization formats**  
   - **INT8**: 8‑bit signed integers, range roughly $[-128, 127]$.  
   - **UINT8**: 8‑bit unsigned integers, range $[0, 255]$.  
   - **FP16**: 16‑bit floating point (half‑precision).  

3. **Two main workflows**  
   - **Post‑Training Quantization (PTQ)** – Train the model in FP32, then convert it once you have a trained checkpoint. Fast, but may lose a few percent of accuracy.  
   - **Quantization‑Aware Training (QAT)** – Simulate quantization during training, allowing the optimizer to adapt weights. Usually recovers most of the lost accuracy.  

4. **What actually changes**  
   - **Weights** and **activations** are stored as integers.  
   - A **scale** $s$ and **zero‑point** $z$ map integer $q$ back to real value $r$:  
     $$ r = s \times (q - z) $$  
   - During inference, arithmetic is performed on integers, then the result is de‑scaled to real numbers only when needed (e.g., for the final output).  

5. **Benefits**  
   - **Memory**: INT8 uses 4× less memory than FP32.  
   - **Latency**: Integer arithmetic is faster on many CPUs/NPUs.  
   - **Power**: Less data movement → lower energy consumption, crucial for battery‑powered devices.  

---

## Real-life example  
Imagine a **smart thermostat** that runs a tiny language model to understand voice commands (“set temperature to 22 degrees”). The device has only a low‑power ARM Cortex‑M processor with 256 KB RAM. An FP32 model of 1 MB would not fit, and even if it did, inference would be sluggish, draining the battery quickly. By quantizing the model to INT8, the size shrinks to 250 KB, fits comfortably in RAM, and runs 3–4× faster, allowing the thermostat to respond instantly while staying on a single AA battery for months.  

---

## Math  
The core quantization equation is:  

$$ q = \text{round}\!\left(\frac{r}{s}\right) + z $$  

where  
- $r$ = real (FP32) value,  
- $s$ = **scale**, a positive floating‑point number that determines the step size,  
- $z$ = **zero‑point**, an integer that aligns the integer zero with the real zero,  
- $\text{round}(\cdot)$ = nearest‑integer rounding,  
- $q$ = resulting integer (e.g., int8).  

During de‑quantization (back to real):  

$$ r = s \times (q - z) $$  

These simple linear maps keep the relative ordering of values while drastically reducing the bit‑width.  

---

## Code  
Below is a minimal PyTorch example that trains a tiny linear model, then applies **post‑training static INT8 quantization** using `torch.quantization`.

```python
import torch
import torch.nn as nn
import torch.quantization as quant

# 1. Define a simple FP32 model
class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(10, 2)          # 10‑in, 2‑out
    def forward(self, x):
        return self.fc(x)

model_fp32 = SimpleModel()
model_fp32.eval()                         # inference mode

# 2. Prepare the model for static quantization
model_fp32.qconfig = quant.get_default_qconfig('fbgemm')  # choose INT8 backend
quant.prepare(model_fp32, inplace=True)   # inserts observers

# 3. Calibrate with a few representative inputs
dummy_input = torch.randn(5, 10)          # 5 samples, 10 features each
model_fp32(dummy_input)                  # run once to collect stats

# 4. Convert to a quantized INT8 model
model_int8 = quant.convert(model_fp32, inplace=False)

# 5. Test the quantized model
with torch.no_grad():
    out_fp32 = model_fp32(dummy_input)
    out_int8 = model_int8(dummy_input)

print('FP32 output:', out_fp32)
print('INT8 output:', out_int8)
```

**Line‑by‑line explanation**

1. Import PyTorch modules.  
2. Define a one‑layer linear network (`nn.Linear`).  
3. Instantiate the model and set it to evaluation mode (required for quantization).  
4. Assign a quantization configuration (`qconfig`) that tells PyTorch to use INT8 with the `fbgemm` backend (optimized for x86).  
5. `quant.prepare` inserts *observers* that will record min/max statistics of tensors during a forward pass.  
6. Run a few dummy inputs through the model – this is the **calibration** step.  
7. `quant.convert` replaces the original FP32 modules with their quantized counterparts.  
8. Finally, we compare the outputs of the original and quantized models. The numbers are close, showing that accuracy loss is minimal.  

---

## Common mistakes  
| Mistake | Why it happens | How to fix it |
|---------|----------------|---------------|
| Forgetting to call `model.eval()` before quantization | Observers behave differently in train mode | Always switch to evaluation mode first |
| Using a calibration set that is not representative | Scale/zero‑point become inaccurate → large error | Sample data that reflects the real input distribution |
| Mixing quantized and non‑quantized layers without proper wrappers | Runtime errors or silent precision loss | Use `torch.nn.quantized` modules or let `prepare` handle it automatically |
| Assuming INT8 works for all operations | Some ops (e.g., certain activations) lack INT8 kernels | Use QAT or fallback to FP16 for those layers |

---

## Key takeaways  
- Quantization maps high‑precision numbers to low‑precision integers using a simple linear transform.  
- It dramatically reduces model size, latency, and power consumption, enabling deployment on constrained hardware.  
- Two main paths: **Post‑Training Quantization** (quick, slight accuracy drop) and **Quantization‑Aware Training** (more work, better accuracy).  
- Proper calibration and keeping the model in `eval` mode are essential for a successful conversion.  

---

## Practice  
1. **Calibration experiment**: Train a small PyTorch CNN on MNIST, then apply PTQ. Measure the top‑1 accuracy before and after quantization. Report the size reduction.  
2. **Scale/zero‑point calculation**: Given a tensor with min = ‑2.5 and max = 3.5, compute the INT8 scale $s$ and zero‑point $z$ assuming symmetric quantization (zero‑point = 0). Show the quantized integer values for the element 1.2.  
3. **Quantization‑aware training**: Modify the MNIST CNN from exercise 1 to use `torch.quantization.prepare_qat` and train for a few epochs. Compare the final accuracy with the PTQ version.  

---