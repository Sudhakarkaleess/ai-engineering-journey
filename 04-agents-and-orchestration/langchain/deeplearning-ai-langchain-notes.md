# LangChain for LLM Application Development (DeepLearning.AI / Coursera)

Structured notes and code references from the DeepLearning.AI **LangChain for LLM Application Development** course. This file will be expanded module by module.

## Course Progress
- [x] **Module 1:** Introduction
- [x] **Module 2:** Models
- [x] **Module 3:** Prompts
- [x] **Module 4:** Output Parsers
- [ ] **Module 5:** Memory *(upcoming)*
- [ ] **Module 6:** Chains *(upcoming)*
- [ ] **Module 7:** Question & Answer over Documents / RAG *(upcoming)*
- [ ] **Module 8:** Evaluation *(upcoming)*
- [ ] **Module 9:** Agents *(upcoming)*

---

## 1. Introduction

### The Legacy Issue (Before LangChain)
Building an LLM app directly with raw provider SDKs required writing repetitive boilerplate ("glue code") for every project:
- Different SDKs and response formats for OpenAI, Google Gemini, Anthropic, and open-source models.
- Manual string manipulation to build prompts and brittle regex/`json.loads()` hacks to parse responses.
- Tight vendor lock-in: switching from OpenAI to Gemini meant rewriting large parts of your codebase.

### How LangChain Addresses It
**LangChain** provides a **standard, modular framework** where every component (prompts, models, parsers, retrievers, tools) shares the same interface (`.invoke()`, `.batch()`, `.stream()`) and can be snapped together using **LCEL** (`prompt | model | parser`).

---

## 2. Models

### The Legacy Issue: Vendor-Specific SDKs & Response Shapes
Without LangChain, every LLM provider has a completely different client, method name, and response structure:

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
**Problem:** If you build your app around OpenAI and later want to move to Vertex AI Gemini (for cost, latency, or GCP compliance), you have to rewrite every API call and response extractor.

### How LangChain Addresses It: Unified `ChatModel` Interface
LangChain wraps every provider behind the **same interface**. You always call `.invoke()` and always read `response.content`:

```python
from langchain_openai import ChatOpenAI
from langchain_google_vertexai import ChatVertexAI

# Swap the model in 1 line — the rest of your app stays identical
chat = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)
# chat = ChatVertexAI(model="gemini-2.5-flash", temperature=0.0)

response = chat.invoke("Explain what an API is in one sentence.")
print(response.content)  # Always .content regardless of provider
```

### Key Model Parameters
| Parameter | Meaning | Typical Setting |
|---|---|---|
| `model` | Which model to call (e.g., `gpt-4o-mini`, `gemini-2.5-flash`) | Fast/cheap model for dev |
| `temperature` | Controls randomness (`0.0` = deterministic, `1.0` = creative) | `0.0` for extraction/structured tasks; `0.7` for brainstorming |
| `max_tokens` | Caps response length | Always set in production to control cost |

> **Note on Course vs. Modern LangChain:** In the original videos, `ChatOpenAI` is imported from `langchain.chat_models`. In modern LangChain, integrations live in dedicated packages (`langchain-openai`, `langchain-google-vertexai`) and use `.invoke()`.

---

## 3. Prompts (Prompt Templates)

### The Legacy Issue: Hardcoded f-strings & Mixed Roles
Using raw Python f-strings works for a 1-line demo, but breaks down quickly in real apps:

```python
# Legacy / Raw f-string approach
style = "calm, polite American English"
review = "Arrr, I be fuming that me blender lid flew off!"

# Problems:
# 1. Prompt text is tightly coupled to variables right where it's executed
# 2. Hard to separate trusted system instructions from untrusted user input
# 3. Not easily reusable, versionable, or composable into pipelines
prompt = f"""Translate the text delimited by triple backticks into a {style} style.
text: ```{review}```"""
```

### How LangChain Addresses It: `ChatPromptTemplate`
`ChatPromptTemplate` turns prompts into **reusable, structured blueprints** with explicit roles (`system`, `human`, `ai`):

```python
from langchain_core.prompts import ChatPromptTemplate

template = ChatPromptTemplate.from_messages([
    ("system", "Translate the customer review into a {style} tone."),
    ("human", "{review}")
])

# Reuse the same template anywhere with different inputs
messages = template.format_messages(
    style="calm, polite American English",
    review="Arrr, I be fuming that me blender lid flew off!"
)

response = chat.invoke(messages)
print(response.content)
```
**Benefits:**
- Clean separation of **system instructions** (rules/persona) vs. **human input** (helps reduce prompt injection risk).
- Easy to store, version, and plug directly into chains (`template | chat`).

---

## 4. Output Parsers

### The Legacy Issue: Unpredictable Free-Form Text Breaks Downstream Code
LLMs naturally return conversational strings—even when you ask for JSON:

```python
# Legacy / Raw LLM response
raw_output = '''Sure! Here is the extracted JSON:
```json
{
  "gift": true,
  "delivery_days": "two days",
  "price_value": "slightly more expensive"
}
```
Hope this helps!'''

import json
json.loads(raw_output)  # CRASHES! JSONDecodeError because of extra text & markdown fences
```
**Problems:**
- Extra conversational text (`"Sure! Here is..."`) or markdown fences (` ```json `) break `json.loads()`.
- Wrong data types (`"two days"` string instead of `2` integer; string instead of list).
- Developers end up writing fragile regex stripping and manual `try/except` validation logic everywhere.

### How LangChain Addresses It: Structured Output Parsers

#### A. Course Approach (`ResponseSchema` + `StructuredOutputParser`)
1. Define expected fields with `ResponseSchema` (`gift`, `delivery_days`, `price_value`).
2. Call `parser.get_format_instructions()` and inject those formatting rules into your prompt automatically.
3. Call `parser.parse(response.content)` to strip markdown fences and return a clean Python `dict`.

#### B. Modern Production Approach (Pydantic + `.with_structured_output()`)
Modern LangChain uses **Pydantic** + native model structured output / tool-calling mode, guaranteeing both valid JSON **and** strict Python type validation:

```python
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI

class ReviewExtraction(BaseModel):
    gift: bool = Field(description="Was the item purchased as a gift for someone else?")
    delivery_days: int = Field(description="How many days did delivery take? -1 if not mentioned.")
    price_value: list[str] = Field(description="Sentences mentioning value or price.")

chat = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)
structured_llm = chat.with_structured_output(ReviewExtraction)

result = structured_llm.invoke(
    "This leaf blower is pretty amazing. It arrived in two days, just in time for my wife's anniversary present. Slightly more expensive than others, but worth it."
)

print(result)               # Validated ReviewExtraction object
print(result.delivery_days) # 2 (guaranteed int, not "two days")
print(result.gift)          # True (guaranteed bool)
```

#### Putting It All Together (LCEL Pipeline)
```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "Extract structured details from the customer review."),
    ("human", "{review}")
])

chain = prompt | structured_llm
result = chain.invoke({"review": "Arrived in 3 days. Bought it for myself. Great price!"})
```

---

## Quick Comparison: Legacy vs. LangChain (Modules 1–4)

| Area | Legacy Problem | LangChain Solution |
|---|---|---|
| **Models** | Different SDKs & response paths per vendor | Unified `ChatModel` (`.invoke()` → `.content`), 1-line model swap |
| **Prompts** | Messy f-strings mixing instructions & data | Reusable `ChatPromptTemplate` with explicit `system`/`human` roles |
| **Outputs** | Conversational text & markdown break `json.loads()` | Output Parsers / Pydantic `.with_structured_output()` for validated objects |
| **Glue Code** | Manual boilerplate tying steps together | Clean LCEL pipelines (`prompt \| model \| parser`) |

---

*Next up to add: **Module 5 — Memory** (`ConversationBufferMemory`, `ConversationBufferWindowMemory`, `ConversationSummaryMemory`, and modern LangGraph state/checkpointers).*
