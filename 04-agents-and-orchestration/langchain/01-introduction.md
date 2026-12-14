# Module 1: Introduction to LangChain (360° Evolution)

[← Back to LangChain Index](./README.md) | [Next: Models →](./02-models.md)

---

## What is LangChain?
**LangChain** is an open-source framework for building applications powered by Large Language Models (LLMs). It provides modular, composable building blocks for **Models, Prompts, Output Parsers, Memory, Chains, RAG (Q&A), Evaluation, and Agents**.

---

## The Legacy Issue (Before LangChain) — Concrete Example

Imagine you are building a **Support Ticket Classifier** that takes a user complaint and returns structured JSON (`category`, `priority`) so your backend can route it to the right team.

### Before LangChain (Raw SDK + Manual Glue Code)
```python
# BEFORE LANGCHAIN: Raw SDK + f-string + fragile JSON parsing
import json
from openai import OpenAI

client = OpenAI()

def classify_ticket(ticket_text: str) -> dict:
    # 1. Hardcoded f-string (hard to reuse or separate system vs. user roles)
    prompt = f"""Classify this support ticket into JSON with keys 'category' and 'priority' (P1/P2/P3).
    Ticket: {ticket_text}"""

    # 2. Tightly coupled to OpenAI's exact SDK & response structure
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    raw_text = response.choices[0].message.content

    # 3. Fragile parsing: crashes if the LLM wraps JSON in ```json ... ``` or adds commentary!
    return json.loads(raw_text)

classify_ticket("Our production Cloud Run API is returning 500 errors!")
```

**Sample Execution Output (Legacy Failure):**
```text
# What the LLM actually returned as raw_text:
Sure! Here is the classification:
```json
{"category": "technical", "priority": "P1"}
```

# Result of json.loads(raw_text):
Traceback (most recent call last):
  File "app.py", line 18, in classify_ticket
    return json.loads(raw_text)
json.decoder.JSONDecodeError: Expecting value: line 1 column 1 (char 0)
```

**Problems with the legacy approach:**
1. **Vendor lock-in:** Moving from OpenAI to Google Cloud **Vertex AI (Gemini)** requires rewriting the client, method call, and response extraction.
2. **Fragile output parsing:** `json.loads()` crashes on markdown fences (` ```json `) or extra text like *"Sure! Here is your JSON:"*.
3. **No built-in production features:** Streaming, async execution, batching, retries, fallbacks, and tracing all have to be hand-coded.

---

## How LangChain Overcomes It (Modern Production Example)

The exact same **Support Ticket Classifier** in modern LangChain — clean, type-safe, and **swappable between OpenAI and GCP Vertex AI in 1 line**:

```python
# WITH MODERN LANGCHAIN (LCEL + Pydantic + Provider-Agnostic)
from typing import Literal
from pydantic import BaseModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_vertexai import ChatVertexAI
# Swap 1 line to use OpenAI instead:
# from langchain_openai import ChatOpenAI

class TicketClassification(BaseModel):
    category: Literal["billing", "technical", "account", "other"]
    priority: Literal["P1", "P2", "P3"]

prompt = ChatPromptTemplate.from_messages([
    ("system", "Classify the customer support ticket accurately."),
    ("human", "{ticket}"),
])

# Works identically with ChatVertexAI (GCP) or ChatOpenAI!
model = ChatVertexAI(model="gemini-2.5-flash", temperature=0.0)
chain = prompt | model.with_structured_output(TicketClassification)

result = chain.invoke({"ticket": "Our production Cloud Run API is returning 500 errors!"})
print("Object:", result)
print("Category:", result.category)
print("Priority:", result.priority)
```

**Sample Execution Flow & Output:**
```text
Step 1 [prompt] -> Formats SystemMessage + HumanMessage("Our production Cloud Run API is returning 500 errors!")
Step 2 [model]  -> Vertex AI Gemini 2.5 Flash returns schema-locked JSON matching TicketClassification
Step 3 [parser] -> Pydantic validates & returns TicketClassification instance

Object:   category='technical' priority='P1'
Category: technical
Priority: P1
```

---

## The 3-Era Evolution of LangChain (360° View)

| Era | Approach | Typical Syntax | Status Today |
|---|---|---|---|
| **1. Pre-LangChain (Raw SDKs)** | Direct calls to `openai.ChatCompletion.create()`, raw f-strings, manual `json.loads()` | `openai.ChatCompletion.create(...)` | Legacy (`openai<1.0` deprecated) |
| **2. Classic LangChain (2023 Course)** | Monolithic `langchain` package with `LLMChain`, `SequentialChain`, `ConversationChain`, `StructuredOutputParser` | `chain.run(...)`, `chat(messages)` | Deprecated / moved to `langchain-classic` |
| **3. Modern LangChain (Current Production)** | Modular packages (`langchain-core`, `langchain-openai`, `langchain-google-vertexai`), **LCEL** (`\|`), Pydantic `.with_structured_output()`, and **LangGraph** | `(prompt \| model \| parser).invoke(...)` | **Current Industry Standard** |

---

## Key Takeaways
- Learn the **concepts** from Andrew Ng's DeepLearning.AI course (they are timeless: prompting, parsing, memory, chaining, routing).
- Write **production code** using **LCEL**, **Pydantic**, and **LangGraph** — and use `ChatVertexAI` whenever deploying on Google Cloud.
