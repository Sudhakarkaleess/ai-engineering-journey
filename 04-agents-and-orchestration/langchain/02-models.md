# Module 2: Models

[← Previous: Introduction](./01-introduction.md) | [Index](./README.md) | [Next: Prompts →](./03-prompts.md)

---

## The Legacy Issue: Vendor-Specific SDKs & Response Shapes
Without LangChain, every LLM provider exposes a completely different client, method name, and response structure:

```python
# Legacy / Raw OpenAI SDK
from openai import OpenAI
client = OpenAI()
resp = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Explain API in one sentence."}]
)
text = resp.choices[0].message.content  # OpenAI-specific path

# Legacy / Raw Google GenAI SDK (completely different API & response path!)
from google import genai
client = genai.Client()
resp = client.models.generate_content(
    model="gemini-2.5-flash",
    contents="Explain API in one sentence."
)
text = resp.text  # Google-specific path
```

**Problem:** If your app is built directly on OpenAI's SDK and you later want to move to Google Vertex AI Gemini (for cost, latency, or GCP enterprise privacy), you have to rewrite every model call and response extractor.

---

## How LangChain Addresses It: Unified `ChatModel` Interface
LangChain wraps every provider behind the **same `ChatModel` interface**. You always call `.invoke()` and always read `response.content`:

```python
from langchain_openai import ChatOpenAI
from langchain_google_vertexai import ChatVertexAI

# Swap providers in 1 line — the rest of your app stays identical
chat = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)
# chat = ChatVertexAI(model="gemini-2.5-flash", temperature=0.0)

response = chat.invoke("Explain what an API is in one sentence.")
print(response.content)  # Always .content regardless of provider
```

---

## Key Model Parameters

| Parameter | Meaning | Recommended Setting |
|---|---|---|
| `model` | Which model to call (e.g., `gpt-4o-mini`, `gemini-2.5-flash`) | Fast/cheap model for dev & iteration |
| `temperature` | Controls randomness (`0.0` = deterministic, `1.0` = creative) | `0.0` for extraction/JSON/factual tasks; `0.7` for creative writing |
| `max_tokens` | Caps the length of the generated response | Always set in production to prevent cost spikes |

> **Course vs. Modern LangChain Note:** In the original Coursera videos, you may see `from langchain.chat_models import ChatOpenAI`. In modern LangChain, provider integrations live in dedicated packages (`langchain-openai`, `langchain-google-vertexai`) and use `.invoke()`.
