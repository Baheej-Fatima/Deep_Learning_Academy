"""Configurable LLM provider. The API key stays in backend/.env and is never sent to the frontend."""
import os, time, httpx

class LLMError(Exception): pass

MAX_WAIT = 20   # seconds we are willing to sleep on a rate limit

def _post(url, **kw):
    """POST with automatic wait-and-retry on 429. A long wait (for example a daily limit) is reported instead of slept."""
    for attempt in range(3):
        r = httpx.post(url, **kw)
        if r.status_code == 413: raise LLMError("too_large")
        if r.status_code != 429: return r
        try: wait = float(r.headers.get("retry-after", 10))
        except (TypeError, ValueError): wait = 10.0
        if wait > MAX_WAIT or attempt == 2: raise LLMError(f"rate_limited:{int(wait)}")
        time.sleep(wait + 0.5)

GROQ_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]   # tried in order when AI_MODEL is not set

def _err(e, key):
    body = ""
    if isinstance(e, httpx.HTTPStatusError):
        try: body = " | " + e.response.text[:200]
        except Exception: pass
    return ("provider_error: " + str(e) + body).replace(key, "***")[:400]

def _groq(prompt, key):
    models = [os.getenv("AI_MODEL")] if os.getenv("AI_MODEL") else GROQ_MODELS
    last = None
    for model in models:
        body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 6000, "temperature": 0.4}
        if "gpt-oss" in model: body["reasoning_effort"] = "low"
        try:
            r = _post("https://api.groq.com/openai/v1/chat/completions", headers={"Authorization": "Bearer " + key}, json=body, timeout=120)
            r.raise_for_status()
            text = r.json()["choices"][0]["message"].get("content")
            if not text: raise LLMError("the model returned an empty answer (it may have run out of tokens); try again")
            return text
        except httpx.HTTPStatusError as e:
            last = e
            if e.response.status_code not in (404, 400): raise   # model missing: try the next one
    raise last

def complete(prompt: str) -> str:
    prov = os.getenv("AI_PROVIDER", "gemini").lower(); key = os.getenv("AI_API_KEY", "").strip()
    if not key: raise LLMError("not_configured")
    try:
        if prov == "groq": return _groq(prompt, key)
        if prov == "gemini":
            model = os.getenv("AI_MODEL", "gemini-2.0-flash")
            r = _post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent", params={"key": key},
                           json={"contents": [{"parts": [{"text": prompt}]}]}, timeout=120)
            r.raise_for_status(); return r.json()["candidates"][0]["content"]["parts"][0]["text"]
        if prov == "anthropic":
            model = os.getenv("AI_MODEL", "claude-sonnet-5-5")
            r = _post("https://api.anthropic.com/v1/messages", headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
                           json={"model": model, "max_tokens": 3000, "messages": [{"role": "user", "content": prompt}]}, timeout=120)
            r.raise_for_status(); return r.json()["content"][0]["text"]
    except (httpx.HTTPError, KeyError, IndexError) as e:
        raise LLMError(_err(e, key))
    raise LLMError("unknown AI_PROVIDER (use groq, gemini or anthropic)")
