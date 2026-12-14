# Module 1: Introduction to LangChain (360° Evolution)

[← Back to LangChain Index](./README.md) | [Next: Models →](./02-models.md)

---

## What is LangChain?
**LangChain** is an open-source framework for building applications powered by Large Language Models (LLMs). It provides modular, composable building blocks for **Models, Prompts, Output Parsers, Memory, Chains, RAG (Q&A), Evaluation, and Agents**.

---

## The 3-Era Evolution of LangChain (360° View)

Understanding how LangChain evolved helps you read older tutorials (like the 2023 DeepLearning.AI Coursera notebooks) **and** write modern production code today:

| Era | Approach | Typical Syntax | Status Today |
|---|---|---|---|
| **1. Pre-LangChain (Raw SDKs)** | Direct calls to `openai.ChatCompletion.create()`, raw f-strings, manual JSON/regex parsing | `openai.ChatCompletion.create(...)` | Legacy (`openai<1.0` deprecated) |
| **2. Classic LangChain (2023 Course)** | Monolithic `langchain` package with `LLMChain`, `SequentialChain`, `ConversationChain`, `StructuredOutputParser` | `chain.run(...)`, `chat(messages)` | Deprecated / moved to `langchain-classic` |
| **3. Modern LangChain (Current Production)** | Modular packages (`langchain-core`, `langchain-openai`, `langchain-google-vertexai`), **LCEL** (`\|`), Pydantic `.with_structured_output()`, and **LangGraph** for memory & routing | `(prompt \| model \| parser).invoke(...)` | **Current Industry Standard** |

---

## Why LangChain Evolved
1. **Package bloat → Modular packages:** Everything used to live in one huge `langchain` package. Now core abstractions live in `langchain-core`, and each provider lives in its own lightweight package (`langchain-openai`, `langchain-google-vertexai`, `langchain-anthropic`).
2. **Rigid classes → Composable LCEL (`|`):** Classic classes like `LLMChain`, `SimpleSequentialChain`, and `RouterChain` hid prompts/logic inside opaque wrappers and didn't support streaming or async well. **LCEL** (`prompt | model | parser`) gives streaming (`.stream()`), async (`.ainvoke()`), batching (`.batch()`), retries, and tracing automatically.
3. **Brittle string parsing → Native Structured Outputs:** Modern LLMs natively support JSON Schema / Tool Calling, making Pydantic `.with_structured_output()` far more reliable than injecting text formatting instructions.
4. **In-memory chains → Stateful LangGraph:** Complex memory, multi-user persistence, branching/routing, and agents moved to **LangGraph**, which provides durable state and database checkpointers.

---

## Key Takeaways
- Learn the **concepts** from the DeepLearning.AI course (they are timeless: prompting, parsing, memory management, chaining, routing).
- Write **production code** using **LCEL**, **Pydantic**, and **LangGraph** — and swap `ChatOpenAI` with `ChatVertexAI` whenever deploying on Google Cloud.
