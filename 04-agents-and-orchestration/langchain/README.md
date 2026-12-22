# LangChain for LLM Application Development (DeepLearning.AI / Coursera)

Complete **360° study notes** from the DeepLearning.AI **LangChain for LLM Application Development** course — covering **every course notebook example**, the **legacy problem before LangChain**, and the **modern production equivalent (LCEL, Pydantic, LangGraph, Vertex AI)**.

## Course Modules & Progress

| # | Module | Status | Notes |
|---|---|---|---|
| 1 | Introduction (360° Evolution) | ✅ Completed | [01-introduction.md](./01-introduction.md) |
| 2 | Models | ✅ Completed | [02-models.md](./02-models.md) |
| 3 | Prompts | ✅ Completed | [03-prompts.md](./03-prompts.md) |
| 4 | Output Parsers | ✅ Completed | [04-output-parsers.md](./04-output-parsers.md) |
| 5 | Memory | ✅ Completed | [05-memory.md](./05-memory.md) |
| 6 | Chains | ✅ Completed | [06-chains.md](./06-chains.md) |
| 7 | Q&A over Documents (RAG) | ⬜ Upcoming (360° Guide) | [Original Notebook](./deeplearning-ai-original-notes/04-qa-over-documents.md) |
| 8 | Evaluation | ⬜ Upcoming (360° Guide) | [Original Notebook](./deeplearning-ai-original-notes/05-evaluation.md) |
| 9 | Agents | ⬜ Upcoming (360° Guide) | [Original Notebook](./deeplearning-ai-original-notes/06-agents.md) |

---

## Original DeepLearning.AI Course Notebooks (`deeplearning-ai-original-notes/`)

- [01-models-prompts-parsers.md](./deeplearning-ai-original-notes/01-models-prompts-parsers.md)
- [02-memory.md](./deeplearning-ai-original-notes/02-memory.md)
- [03-chains.md](./deeplearning-ai-original-notes/03-chains.md)
- [04-qa-over-documents.md](./deeplearning-ai-original-notes/04-qa-over-documents.md)
- [05-evaluation.md](./deeplearning-ai-original-notes/05-evaluation.md)
- [06-agents.md](./deeplearning-ai-original-notes/06-agents.md)

---

## 360° Evolution Cheat Sheet (Before → 2023 Course → Modern Production)

| Module | Legacy (Pre-LangChain) | Classic Course (2023) | Modern Production (Current) |
|---|---|---|---|
| **Models** | `openai.ChatCompletion.create(...)` | `ChatOpenAI(...)` + `chat(msgs)` | `langchain-openai` / `langchain-google-vertexai` / `init_chat_model` + `.invoke()` |
| **Prompts** | Raw Python f-strings | `ChatPromptTemplate.from_template()` | `ChatPromptTemplate.from_messages([("system", ...), ("human", ...)])` |
| **Parsers** | Fragile `json.loads()` on strings | `ResponseSchema` + `StructuredOutputParser` | **Pydantic `BaseModel`** + `.with_structured_output()` |
| **Memory** | Manual `messages = []` list | `ConversationChain` + `Conversation*Memory` | **LangGraph Checkpointers** (`InMemorySaver`/`PostgresSaver`) + `trim_messages` |
| **Single Chain** | Manual function calls | `LLMChain(llm, prompt).run()` | **LCEL:** `(prompt \| llm \| StrOutputParser()).invoke(...)` |
| **Sequential** | Nested calls / dict passing | `SimpleSequentialChain` / `SequentialChain` | `{"key": c1} \| c2` & `RunnablePassthrough.assign(...)` |
| **Routing** | `if/elif` or prompt JSON hacks | `MultiPromptChain` + `LLMRouterChain` | Pydantic `Literal` + `.with_structured_output()` / **LangGraph conditional edges** |
