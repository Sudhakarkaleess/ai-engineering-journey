# Module 2: Models (Legacy → Course → Modern)

[← Previous: Introduction](./01-introduction.md) | [Index](./README.md) | [Next: Prompts →](./03-prompts.md)

---

## 1. The Legacy Issue: Direct Raw API Calls

### A. Andrew Ng Course Example (Raw OpenAI SDK v0.x)
In the course notebook, Andrew Ng first calls OpenAI directly using the legacy `openai` v0.x SDK:

```python
# LEGACY (Pre-LangChain & OpenAI SDK v0.x — removed in openai>=1.0)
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

print(get_completion("What is 1+1?"))
```

**Sample Execution Output:**
```text
1+1 equals 2.
```

### B. Our Custom Example: Why Multi-Provider Raw SDKs Hurt
Notice how completely different the raw SDK code is if you also want to call **Google Gemini** alongside **OpenAI**:

```python
# Raw OpenAI SDK (v1+)
from openai import OpenAI
oa_client = OpenAI()
oa_resp = oa_client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "What is a SQL window function?"}],
)
print(oa_resp.choices[0].message.content)  # OpenAI-specific path

# Raw Google GenAI SDK (completely different method & response path!)
from google import genai
g_client = genai.Client(vertexai=True, project="my-gcp-project", location="us-central1")
g_resp = g_client.models.generate_content(
    model="gemini-2.5-flash",
    contents="What is a SQL window function?",
)
print(g_resp.text)  # Google-specific path
```

**Sample Execution Output (Both SDKs, Two Different Access Paths):**
```text
# OpenAI (oa_resp.choices[0].message.content):
A SQL window function performs a calculation across a set of table rows related to the current row without collapsing them into a single summary row.

# Google GenAI (g_resp.text):
A SQL window function computes values across a set of rows related to the current row (a "window") while keeping individual rows intact.
```

**Problem:** Switching providers or running A/B tests between OpenAI and Vertex AI Gemini forces you to rewrite every API call and response extractor.

---

## 2. Classic LangChain (2023 Course Style)
Andrew Ng's course introduces `ChatOpenAI` to wrap the model behind a clean object:

```python
# CLASSIC LANGCHAIN (Course Notebook — deprecated import & __call__)
from langchain.chat_models import ChatOpenAI

# Use temperature=0.0 for deterministic, repeatable outputs
chat = ChatOpenAI(temperature=0.0, model="gpt-3.5-turbo")

# Classic invocation used __call__ directly:
# response = chat(messages)
```

---

## 3. Modern Production LangChain (OpenAI + GCP Vertex AI Gemini)

Today, provider integrations live in lightweight dedicated packages (`langchain-openai`, `langchain-google-vertexai`), and **every model** supports `.invoke()`, `.stream()`, `.batch()`, and `await .ainvoke()`.

### Side-by-Side: OpenAI vs. GCP Vertex AI (Gemini)
```python
# Option 1: OpenAI
from langchain_openai import ChatOpenAI
chat = ChatOpenAI(model="gpt-4o-mini", temperature=0.0, max_tokens=500)

# Option 2: Google Cloud Vertex AI (uses IAM Service Account — no API key needed!)
from langchain_google_vertexai import ChatVertexAI
chat = ChatVertexAI(model="gemini-2.5-flash", temperature=0.0, max_tokens=500)

# Option 3: Universal provider-agnostic initializer
from langchain.chat_models import init_chat_model
chat = init_chat_model("gemini-2.5-flash", model_provider="google_vertexai", temperature=0.0)

response = chat.invoke("What is 1+1?")
print(type(response))
print(response.content)  # Always .content regardless of provider!
```

**Sample Execution Output:**
```text
<class 'langchain_core.messages.ai.AIMessage'>
1 + 1 = 2.
```

### Our Custom Teaching Example: Streaming & Batching (Data Engineering Q&A)
One huge advantage of modern LangChain models is getting **token streaming** and **parallel batching** for free:

```python
from langchain_google_vertexai import ChatVertexAI

llm = ChatVertexAI(model="gemini-2.5-flash", temperature=0.0, max_tokens=300)

# 1. Streaming tokens (great for Cloud Run / FastAPI chat UIs)
for chunk in llm.stream("Explain BigQuery partitioning vs clustering in 3 bullet points."):
    print(chunk.content, end="", flush=True)

# 2. Parallel batching (process multiple questions concurrently)
questions = [
    "What does GROUP BY do in SQL?",
    "What is the difference between INNER JOIN and LEFT JOIN?",
    "What is pgvector used for?",
]
answers = llm.batch(questions)
for q, a in zip(questions, answers):
    print(f"\nQ: {q}\nA: {a.content}")
```

**Sample Execution Output (Streaming + Parallel Batch):**
```text
# 1. Streamed output (tokens print incrementally as generated):
- Partitioning divides a table into segments (e.g., by date) to reduce scanned bytes and lower query cost.
- Clustering sorts data within each partition by up to 4 columns for faster filtering and aggregation.
- Best practice: Partition by date/timestamp first, then cluster by high-cardinality filter columns like user_id.

# 2. Batch output (all 3 questions executed concurrently):
Q: What does GROUP BY do in SQL?
A: GROUP BY groups rows with the same values in specified columns so aggregate functions (COUNT, SUM, AVG) can summarize each group.

Q: What is the difference between INNER JOIN and LEFT JOIN?
A: INNER JOIN returns only matching rows from both tables; LEFT JOIN returns all rows from the left table plus matched rows (or NULLs) from the right table.

Q: What is pgvector used for?
A: pgvector is a PostgreSQL extension for storing vector embeddings and running similarity search for RAG and AI apps.
```

---

## Key Parameters & Evolution Summary

| What Changed | Classic Course (2023) | Modern Production (Current) |
|---|---|---|
| **Import** | `from langchain.chat_models import ChatOpenAI` | `from langchain_openai import ChatOpenAI` / `ChatVertexAI` / `init_chat_model` |
| **Model name** | `gpt-3.5-turbo` / `gpt-3.5-turbo-0301` | `gpt-4o-mini`, `gemini-2.5-flash`, `claude-sonnet-4` |
| **Calling the model** | `chat(messages)` | `.invoke()`, `.stream()`, `.batch()`, `await .ainvoke()` |
| **GCP Security** | Required OpenAI API key | `ChatVertexAI` authenticates via GCP **IAM Service Accounts** |

- **`temperature=0.0`**: Best for extraction, SQL generation, routing, and JSON outputs.
- **`temperature=0.7–0.9`**: Used for creative naming, brainstorming, or varied copy.
