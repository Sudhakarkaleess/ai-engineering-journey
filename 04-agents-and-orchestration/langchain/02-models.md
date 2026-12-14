# Module 2: Models (Legacy → Course → Modern)

[← Previous: Introduction](./01-introduction.md) | [Index](./README.md) | [Next: Prompts →](./03-prompts.md)

---

## 1. The Legacy Issue: Direct Raw API Calls (Course Part 1)
In the course notebook, Andrew Ng first shows calling OpenAI directly using the legacy `openai` v0.x SDK:

```python
# LEGACY (Pre-LangChain & OpenAI SDK v0.x — now deprecated)
import os
import openai
from dotenv import load_dotenv, find_dotenv

_ = load_dotenv(find_dotenv())
openai.api_key = os.environ["OPENAI_API_KEY"]

llm_model = "gpt-3.5-turbo"

def get_completion(prompt, model=llm_model):
    messages = [{"role": "user", "content": prompt}]
    response = openai.ChatCompletion.create(
        model=model,
        messages=messages,
        temperature=0,
    )
    return response.choices[0].message["content"]

get_completion("What is 1+1?")
```

### What Was Wrong With This Approach?
1. **Breaking SDK changes:** `openai.ChatCompletion.create` was removed in `openai>=1.0` (replaced by `OpenAI().chat.completions.create(...)`).
2. **Vendor lock-in:** Google's `google-genai` SDK uses `client.models.generate_content(...).text`, while Anthropic uses `client.messages.create(...).content[0].text`. Switching providers meant rewriting every helper function.
3. **No standard streaming/batch/retry interface** across providers.

---

## 2. Classic LangChain (2023 Course Style)
The course introduces `ChatOpenAI` to abstract the model behind a clean object:

```python
# CLASSIC LANGCHAIN (Course Notebook — deprecated import & __call__)
from langchain.chat_models import ChatOpenAI

# Use temperature=0.0 for deterministic, repeatable outputs
chat = ChatOpenAI(temperature=0.0, model="gpt-3.5-turbo")

# Classic invocation used __call__ directly:
# response = chat(messages)
```

---

## 3. Modern Production LangChain (Current Standard)
Today, model integrations live in dedicated provider packages (`langchain-openai`, `langchain-google-vertexai`), models are newer/cheaper/faster (`gpt-4o-mini`, `gemini-2.5-flash`), and **`.invoke()`** replaces calling `chat(...)` directly:

```python
# MODERN LANGCHAIN — OpenAI
from langchain_openai import ChatOpenAI

chat = ChatOpenAI(model="gpt-4o-mini", temperature=0.0, max_tokens=500)
response = chat.invoke("What is 1+1?")
print(response.content)
```

```python
# MODERN LANGCHAIN — Google Cloud Vertex AI (1-line swap!)
from langchain_google_vertexai import ChatVertexAI

chat = ChatVertexAI(model="gemini-2.5-flash", temperature=0.0, max_tokens=500)
response = chat.invoke("What is 1+1?")
print(response.content)
```

```python
# MODERN UNIVERSAL INITIALIZER (init_chat_model — provider-agnostic!)
from langchain.chat_models import init_chat_model

# Switch provider via config/env without changing imports
chat = init_chat_model("gemini-2.5-flash", model_provider="google_vertexai", temperature=0.0)
response = chat.invoke("What is 1+1?")
print(response.content)
```

---

## Key Parameters & Evolution Summary

| What Changed | Classic Course (2023) | Modern Production (Current) |
|---|---|---|
| **Import** | `from langchain.chat_models import ChatOpenAI` | `from langchain_openai import ChatOpenAI` or `init_chat_model(...)` |
| **Model name** | `gpt-3.5-turbo` / `gpt-3.5-turbo-0301` | `gpt-4o-mini`, `gemini-2.5-flash`, `claude-sonnet-4` |
| **Calling the model** | `chat(messages)` | `chat.invoke(messages)` / `chat.stream(...)` / `await chat.ainvoke(...)` |
| **GCP integration** | Required OpenAI API key | `ChatVertexAI` uses IAM Service Accounts (no static API keys!) |

- **`temperature=0.0`**: Best for extraction, routing, classification, and JSON outputs.
- **`temperature=0.7–0.9`**: Used when you want creative naming, brainstorming, or varied copy.
