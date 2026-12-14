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

### What is LangChain?
**LangChain** is an open-source framework for building applications powered by Large Language Models (LLMs). Instead of writing glue code from scratch for every model API, prompt template, parser, vector DB, and tool, LangChain provides **modular, composable building blocks**.

### Why Use LangChain?
- **Model-agnostic:** Swap between OpenAI, Gemini (Vertex AI), Anthropic, or local models with minimal code changes.
- **Reusable components:** Standard interfaces for prompts, output parsers, retrievers, memory, and tools.
- **Composable workflows:** Chain multiple LLM calls and external data sources together cleanly (using LCEL — LangChain Expression Language — and LangGraph for stateful agents).

---

## 2. Models

### What Are Models in LangChain?
LangChain abstracts LLM providers behind a unified **Chat Model** interface (`ChatOpenAI`, `ChatGoogleGenerativeAI`, `ChatVertexAI`, `ChatAnthropic`, etc.).

### Key Parameters to Know
| Parameter | Meaning | Typical Setting |
|---|---|---|
| `model` | Which model to call (e.g., `gpt-4o-mini`, `gemini-2.5-flash`) | Fast/cheap model for dev |
| `temperature` | Controls randomness / creativity (`0.0` = deterministic, `1.0` = creative) | `0.0` for extraction/structured tasks; `0.7` for brainstorming |
| `max_tokens` | Caps the length of the generated response | Always set in production to control cost |

### Example: Calling a Chat Model
```python
from langchain_openai import ChatOpenAI
# Or on GCP / Vertex AI:
# from langchain_google_vertexai import ChatVertexAI

chat = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)
response = chat.invoke("Explain what an API is in one sentence.")
print(response.content)
```

> **Note:** In the original course videos, you may see `ChatOpenAI(temperature=0.0)` imported from `langchain.chat_models`. In modern LangChain, provider integrations live in dedicated packages like `langchain-openai` and `langchain-google-vertexai`, and `.invoke()` is used to call models.

---

## 3. Prompts (Prompt Templates)

### Why Use Prompt Templates Instead of Plain f-strings?
Hardcoding long f-strings gets messy as apps grow. **Prompt Templates** let you:
- Separate **prompt instructions** from **dynamic user inputs** (reusability).
- Format **chat roles** cleanly (`system`, `human`, `ai`).
- Version, test, and reuse prompts across chains and evaluations.

### Example: `ChatPromptTemplate`
```python
from langchain_core.prompts import ChatPromptTemplate

template = ChatPromptTemplate.from_messages([
    ("system", "Translate the customer review into a {style} tone."),
    ("human", "{review}")
])

messages = template.format_messages(
    style="calm, polite American English",
    review="Arrr, I be fuming that me blender lid flew off!"
)

response = chat.invoke(messages)
print(response.content)
```

### Key Takeaway
Use `system` messages for **rules, persona, and formatting constraints**, and `human` messages for **variable user input** (this also helps defend against prompt injection).

---

## 4. Output Parsers

### Why Do We Need Output Parsers?
LLMs return **plain text strings**, but real applications need **structured data** (Python dicts, JSON, Pydantic objects, lists) so downstream code, APIs, or SQL databases can reliably use the result.

### Course Approach: `ResponseSchema` + `StructuredOutputParser`
In the course, you define expected fields using `ResponseSchema`, generate `format_instructions` to inject into the prompt, and parse the LLM's text output back into a Python dictionary:
1. Define schema (e.g., `gift: bool`, `delivery_days: int`, `price_value: list[str]`).
2. Inject `parser.get_format_instructions()` into the prompt so the LLM knows the exact JSON structure to return.
3. Call `parser.parse(response.content)` to convert the string into a Python `dict`.

### Modern Production Approach: Pydantic + `.with_structured_output()`
Modern LangChain simplifies this even further using **Pydantic** models (which automatically validate types and use native model JSON/tool-calling mode):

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

print(result)               # Validated Pydantic object
print(result.delivery_days) # 2
print(result.gift)          # True
```

### Combining Prompt + Model + Parser (LCEL Pattern)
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

## Summary of Modules 1–4
- **Models:** Unified interface to call LLMs (`temperature=0.0` for reliable, deterministic tasks).
- **Prompts:** Reusable `ChatPromptTemplate` separating system rules from user variables.
- **Parsers:** Turn unstructured LLM text into validated JSON/Python objects (via `StructuredOutputParser` in the course, or Pydantic + `.with_structured_output()` in modern production code).

---

*Next up to add: **Module 5 — Memory** (`ConversationBufferMemory`, `ConversationBufferWindowMemory`, `ConversationSummaryMemory`, and modern LangGraph state/checkpointers).*
