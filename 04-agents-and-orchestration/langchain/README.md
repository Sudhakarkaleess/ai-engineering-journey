# LangChain for LLM Application Development (DeepLearning.AI / Coursera)

Modular study notes from the DeepLearning.AI **LangChain for LLM Application Development** course. Each module covers the **legacy issue (before LangChain)**, **how LangChain addresses it**, and **modern production equivalents**.

## Course Modules & Progress

| # | Module | Status | Notes |
|---|---|---|---|
| 1 | Introduction | ✅ Completed | [01-introduction.md](./01-introduction.md) |
| 2 | Models | ✅ Completed | [02-models.md](./02-models.md) |
| 3 | Prompts | ✅ Completed | [03-prompts.md](./03-prompts.md) |
| 4 | Output Parsers | ✅ Completed | [04-output-parsers.md](./04-output-parsers.md) |
| 5 | Memory | ✅ Completed | [05-memory.md](./05-memory.md) |
| 6 | Chains | ⬜ Upcoming | `06-chains.md` |
| 7 | Q&A over Documents (RAG) | ⬜ Upcoming | `07-qa-over-documents.md` |
| 8 | Evaluation | ⬜ Upcoming | `08-evaluation.md` |
| 9 | Agents | ⬜ Upcoming | `09-agents.md` |

---

## Quick Comparison: Legacy vs. LangChain (Modules 1–5)

| Area | Legacy Problem | LangChain Solution |
|---|---|---|
| **Models** | Different SDKs & response paths per vendor | Unified `ChatModel` (`.invoke()` → `.content`), 1-line model swap |
| **Prompts** | Messy f-strings mixing instructions & data | Reusable `ChatPromptTemplate` with explicit `system`/`human` roles |
| **Outputs** | Conversational text & markdown break `json.loads()` | Output Parsers / Pydantic `.with_structured_output()` for validated objects |
| **Memory** | Stateless LLMs & unbounded manual message lists | Window/Token/Summary memory (and LangGraph Checkpointers in production) |
| **Glue Code** | Manual boilerplate tying steps together | Clean LCEL pipelines (`prompt \| model \| parser`) |
