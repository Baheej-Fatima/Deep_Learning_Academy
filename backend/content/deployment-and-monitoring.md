## Learning objectives
- Understand what model **deployment** and **monitoring** mean in the ML lifecycle.  
- Identify common ways to serve a model (REST API, batch jobs, edge devices).  
- Learn the basic components of a monitoring pipeline (metrics, alerts, data drift).  
- Be able to deploy a simple scikit‑learn model with **FastAPI** and add basic monitoring.  

## Introduction
After you have trained a model that predicts well on your validation set, the next step is to make it useful for real users. This step is called **deployment** – moving the model from a research notebook to a production environment where it can receive real inputs and return predictions.  

Once the model is live, you must keep an eye on it. Data that the model sees in the wild can change, hardware can fail, and bugs can appear. **Monitoring** is the systematic collection of information (latency, error rates, input distribution) that lets you detect problems early and act before they hurt users.

## Detailed explanation
1. **Packaging the model** – Serialize the trained object (e.g., `pickle`, `joblib`, `torch.save`).  
2. **Choosing a serving method**  
   - **REST API** – a web server that receives JSON, runs inference, returns JSON.  
   - **Batch inference** – run the model on a scheduled data dump (e.g., nightly).  
   - **Edge/embedded** – compile the model for a device with limited resources.  
3. **Infrastructure** – Containers (Docker), orchestration (Kubernetes), or serverless platforms (AWS Lambda, Google Cloud Functions).  
4. **Monitoring dimensions**  
   - **Performance**: request latency, throughput, CPU/GPU usage.  
   - **Accuracy**: compare predictions to newly labeled data (if available).  
   - **Data drift**: statistical difference between training input distribution and live input distribution.  
5. **Alerting** – set thresholds (e.g., latency > 500 ms) and trigger notifications (email, Slack).  
6. **Logging** – store request/response pairs for offline analysis and debugging.  

## Real‑life example
Imagine a **smart thermostat** company that uses a regression model to predict the optimal heating temperature based on outdoor weather, time of day, and occupancy.  
- **Deployment**: The model is compiled into a tiny binary and shipped to each thermostat (edge deployment).  
- **Monitoring**: The thermostat sends daily summaries: average prediction latency, number of predictions, and a histogram of outdoor temperature values. If the histogram shows many temperatures outside the range seen during training (e.g., a sudden heatwave), the engineering team receives an alert to retrain the model with newer data.

## Math
No heavy math for this topic. The only formula you may encounter is a simple **drift metric** such as the Kolmogorov‑Smirnov statistic:

\[
D = \sup_x \big| F_{\text{train}}(x) - F_{\text{live}}(x) \big|
\]

- \(F_{\text{train}}(x)\) – cumulative distribution of a feature in the training set.  
- \(F_{\text{live}}(x)\) – cumulative distribution of the same feature in live data.  
- \(D\) close to 0 means distributions match; larger \(D\) indicates drift.

## Code
Below is a minimal FastAPI app that loads a scikit‑learn model, serves predictions, and logs basic metrics.

```python
# app.py
import joblib               # 1️⃣ Load the saved model
from fastapi import FastAPI, Request
from pydantic import BaseModel
import time                 # 2️⃣ For latency measurement
import logging

# ---------- 1. Load model ----------
model = joblib.load("model.pkl")   # model.pkl was created with model.save()

# ---------- 2. Define request schema ----------
class Input(BaseModel):
    feature1: float
    feature2: float

# ---------- 3. Create FastAPI app ----------
app = FastAPI()
logger = logging.getLogger("uvicorn.error")   # FastAPI's default logger

# ---------- 4. Prediction endpoint ----------
@app.post("/predict")
async def predict(data: Input, request: Request):
    start = time.time()                     # start timer
    # Convert Pydantic model to list for scikit‑learn
    X = [[data.feature1, data.feature2]]
    y_pred = model.predict(X)[0]             # model inference
    latency = (time.time() - start) * 1000  # ms

    # Log latency and input shape (simple monitoring)
    logger.info(f"latency_ms={latency:.2f} input_len={len(X)}")

    return {"prediction": float(y_pred), "latency_ms": latency}
```

**Line‑by‑line explanation**

1. `joblib` reads the serialized model file.  
2. `FastAPI` creates a lightweight web server; `Request` gives access to request metadata.  
3. `BaseModel` defines the expected JSON payload (`feature1`, `feature2`).  
4. `logger` writes to the console; in production you would ship logs to ELK or CloudWatch.  
5. In the endpoint we start a timer, run `model.predict`, compute latency, log it, and return both prediction and latency.

Run with: `uvicorn app:app --host 0.0.0.0 --port 8000`.

## Common mistakes
| Mistake | Why it hurts | Fix |
|---------|--------------|-----|
| **Hard‑coding file paths** | Fails when container image changes location. | Use environment variables or config files. |
| **No versioning** | You cannot roll back if a new model breaks. | Store model with a version tag (e.g., `model_v3.pkl`). |
| **Ignoring input validation** | Bad inputs cause crashes or silent wrong predictions. | Use Pydantic (as shown) or schema validation. |
| **Only monitoring latency** | Accuracy or data drift may degrade unnoticed. | Add metrics for prediction distribution and drift. |
| **Blocking I/O in the server** | Reduces throughput, increases latency. | Keep inference code non‑blocking or run in a thread pool. |

## Key takeaways
- Deployment moves a model from notebook to a service that can be queried by users or other systems.  
- Choose the serving style that matches latency, scale, and hardware constraints.  
- Monitoring is not optional; track latency, error rates, and data drift.  
- Simple tools (FastAPI, Docker, logging) are enough to build a production‑ready pipeline for many projects.  

## Practice
1. **Package & serve** – Train a `sklearn.linear_model.LinearRegression` on any small dataset, save it with `joblib.dump`, and write a FastAPI endpoint that returns predictions. Test it with `curl`.  
2. **Add a drift metric** – Collect the mean of `feature1` from the training set, then compute the live mean on incoming requests. Log the absolute difference; set an alert if it exceeds 0.5.  
3. **Containerize** – Write a `Dockerfile` that installs the dependencies, copies `app.py` and the model file, and runs `uvicorn`. Build and run the container locally, confirming the API still works.