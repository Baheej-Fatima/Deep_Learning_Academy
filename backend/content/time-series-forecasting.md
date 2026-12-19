## Learning objectives
- Understand what a time‑series is and why forecasting matters.  
- Learn the basic idea of sequence models for prediction.  
- Get familiar with a simple linear model and a recurrent neural network (RNN) for forecasting.  
- Be able to implement a tiny forecasting pipeline in Python.  
- Recognize common pitfalls and how to avoid them.

## Introduction
A **time‑series** is a list of observations recorded in chronological order, e.g., daily temperature, hourly electricity demand, or monthly sales.  
**Forecasting** means using the past values to predict future ones. Unlike static data, time‑series have an inherent order, so we must respect that order when we build models.

## Detailed explanation
1. **Windowing (sliding‑window)** – To predict the next value we create input‑output pairs from the series.  
   - Choose a window size $L$ (e.g., 7 days).  
   - For each position $t$, the input is $[x_{t-L},\dots,x_{t-1}]$ and the target is $x_t$.  
2. **Simple baseline** – The *naïve* forecast simply repeats the last observed value: $\hat{x}_t = x_{t-1}$.  
3. **Linear regression** – Treat each window as a feature vector and fit a linear model:  
   $$\hat{x}_t = \mathbf{w}^\top \mathbf{x}_{t-L:t-1} + b$$  
   where $\mathbf{w}$ are weights and $b$ a bias.  
4. **Recurrent Neural Network (RNN)** – An RNN processes the window sequentially, keeping a hidden state $h$ that summarises past information:  
   $$h_t = \sigma(W_h h_{t-1} + W_x x_t + b_h)$$  
   $$\hat{x}_{t+1} = W_o h_t + b_o$$  
   $\sigma$ is a non‑linear activation (e.g., tanh). The hidden state allows the network to capture patterns like trends or seasonality.

## Real‑life example
Imagine a small bakery that records the number of loaves sold each day. The owner wants to know how many loaves to bake for tomorrow to avoid waste. By feeding the last 7 days of sales into a model, the bakery can forecast tomorrow’s demand, ensuring fresh bread without over‑producing.

## Math
- **Window vector**: $\mathbf{x}_{t-L:t-1} = [x_{t-L}, x_{t-L+1}, \dots, x_{t-1}] \in \mathbb{R}^L$  
- **Linear model**: $\hat{x}_t = \sum_{i=1}^{L} w_i x_{t-i} + b$  
  - $w_i$ – weight for the $i$‑th lag  
  - $b$ – intercept (bias)  
- **Mean Squared Error (MSE)** loss used for training:  
  $$\text{MSE} = \frac{1}{N}\sum_{t=1}^{N} (x_t - \hat{x}_t)^2$$  
  where $N$ is the number of training windows.

## Code
```python
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# 1. Generate a toy series (sinusoid + noise)
np.random.seed(0)
t = np.arange(0, 100, 0.5)
series = np.sin(0.2 * t) + 0.1 * np.random.randn(len(t))

# 2. Create sliding windows
L = 7                     # window length
X, y = [], []
for i in range(L, len(series)):
    X.append(series[i-L:i])   # past L values
    y.append(series[i])       # next value
X, y = np.array(X), np.array(y)

# 3. Fit a simple linear regression
model = LinearRegression()
model.fit(X, y)

# 4. Forecast the next 20 points
forecast = []
last_window = series[-L:]          # most recent L values
for _ in range(20):
    pred = model.predict(last_window.reshape(1, -1))[0]
    forecast.append(pred)
    # shift window to include the new prediction
    last_window = np.append(last_window[1:], pred)

# 5. Plot
plt.plot(t, series, label='observed')
plt.plot(t[-1] + 0.5*np.arange(1, 21), forecast, 'r--', label='forecast')
plt.legend()
plt.show()
```
**Explanation line‑by‑line**  
1. Import needed libraries.  
2. Build a synthetic series (a sine wave with noise).  
3. Loop to create input windows `X` (shape `[samples, L]`) and targets `y`.  
4. Train a `LinearRegression` model on these pairs.  
5. Starting from the most recent window, predict the next point, append it to the forecast list, and slide the window forward (including the new prediction).  
6. Plot the original series and the 20‑step ahead forecast.

## Common mistakes
| Mistake | Why it hurts | Fix |
|---------|--------------|-----|
| Using future data in a window (e.g., $x_{t+1}$ as input) | Leaks information, gives unrealistically low error | Always build windows strictly from past values. |
| Forgetting to scale/normalize data | Large values can dominate the loss, slowing training | Apply `StandardScaler` or min‑max scaling before training. |
| Choosing a window that’s too short for the pattern | Model cannot capture seasonality or trends | Experiment with longer windows or add engineered features (day‑of‑week, month). |
| Evaluating on the same data used for training | Over‑optimistic performance estimate | Reserve a hold‑out set or use time‑series cross‑validation. |

## Key takeaways
- Time‑series forecasting turns a sequence into supervised learning pairs via sliding windows.  
- Simple linear models often work surprisingly well for short‑term forecasts.  
- RNNs (or LSTMs/GRUs) are powerful when the series has complex temporal dependencies.  
- Always respect chronology: never train on future information, and always test on unseen future points.  

## Practice
1. **Window creation**: Write a function `create_windows(series, L)` that returns `X, y` as in the code above. Test it on a random NumPy array.  
2. **Baseline comparison**: Implement the naïve forecast (repeat last value) and compute its MSE on the bakery example from the real‑life section. Compare with the linear regression MSE.  
3. **Extend the model**: Replace `LinearRegression` with `keras.layers.LSTM` (2‑layer) and train for 50 epochs. Observe whether the forecast improves on a noisy sinusoid. (You don’t need to write full code; just outline the changes.)