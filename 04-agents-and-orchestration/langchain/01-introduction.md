# Module 1: Introduction to LangChain

[← Back to LangChain Index](./README.md) | [Next: Models →](./02-models.md)

---

## What is LangChain?
**LangChain** is an open-source framework for building applications powered by Large Language Models (LLMs). It provides modular, composable building blocks for prompts, models, output parsers, memory, document retrieval (RAG), and agents.

---

## The Legacy Issue (Before LangChain)
Building an LLM application directly with raw provider SDKs required writing repetitive boilerplate ("glue code") for every project:
- Every LLM provider (OpenAI, Google Gemini, Anthropic, open-weights) had a different SDK, request format, and response structure.
- Developers manually glued together string prompts, API retries, regex/JSON parsing hacks, conversation history lists, and vector DB queries.
- **Vendor lock-in:** Switching from OpenAI to Google Vertex AI Gemini meant rewriting large parts of the codebase.

---

## How LangChain Addresses It
LangChain standardizes every piece of an LLM workflow behind a common interface (`Runnable`):
- **Unified methods:** Every component supports `.invoke()` (single call), `.batch()` (parallel calls), and `.stream()` (token streaming).
- **Model-agnostic:** Swap LLM providers in one line without changing prompts, parsers, or business logic.
- **Composable pipelines (LCEL):** Chain components cleanly using the pipe operator:
  ```python
  chain = prompt | model | parser
  result = chain.invoke({"topic": "LLMOps"})
  ```

---

## Key Takeaways
- LangChain is the orchestration layer between your application code, LLM providers, and external data/tools.
- Core building blocks covered in the course: **Models → Prompts → Parsers → Memory → Chains → Q&A (RAG) → Evaluation → Agents**.
