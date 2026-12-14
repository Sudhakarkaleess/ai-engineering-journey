# Module 5: Memory

[← Previous: Output Parsers](./04-output-parsers.md) | [Index](./README.md)

---

## The Legacy Issue: LLMs Are Completely Stateless
Every call to an LLM API is **stateless** — the model has zero recollection of previous messages unless you send the conversation history back on every single request.

```python
# Legacy / Raw API approach
# Turn 1
chat.invoke("Hi, my name is Sudhakar.")
# -> "Hello Sudhakar! How can I help you?"

# Turn 2 (no history passed!)
chat.invoke("What is my name?")
# -> "I don't know your name."
```

Even if you manually maintain a `messages = []` list in Python:
```python
messages = []
messages.append({"role": "user", "content": "Hi, my name is Sudhakar."})
# ... append assistant reply ...
# ... 50 turns later ...
```
**Problems with manual list management:**
- **Token explosion & high cost:** Resending the entire chat history on every turn grows costs quadratically.
- **Context window crashes:** Long conversations eventually exceed the model's max token limit.
- **No built-in compression:** Manually trimming or summarizing old turns while preserving key facts requires custom boilerplate.
- **Multi-user isolation:** You have to track separate histories per user/session (`thread_id`) and persist them to a database.

---

## How LangChain Addresses It: Course Memory Types

The DeepLearning.AI course introduces **4 core memory strategies**, each trading off **recall vs. token cost**:

| Memory Type | How It Works | Best For | Trade-off |
|---|---|---|---|
| **`ConversationBufferMemory`** | Stores **every** message verbatim | Short conversations, demos | Grows unbounded; expensive on long chats |
| **`ConversationBufferWindowMemory`** | Keeps only the **last `k` exchanges** (sliding window) | Support bots where only recent turns matter | Forgets older details (e.g., user's name from Turn 1) |
| **`ConversationTokenBufferMemory`** | Keeps recent messages up to a **`max_token_limit`** | Strict token/cost budgets | Drops oldest messages once token cap is hit |
| **`ConversationSummaryBufferMemory`** | Keeps recent messages verbatim + **uses an LLM to summarize older turns** | Long conversations needing full context | Extra LLM call cost to update the summary |

### Example: Course Pattern (`ConversationChain` + Memory)
```python
from langchain_openai import ChatOpenAI
from langchain.chains import ConversationChain
from langchain.memory import (
    ConversationBufferMemory,
    ConversationBufferWindowMemory,
    ConversationSummaryBufferMemory,
)

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)

# 1. Full buffer memory
memory = ConversationBufferMemory()

# 2. Sliding window (keep only last 2 turns)
# memory = ConversationBufferWindowMemory(k=2)

# 3. Summary + recent buffer (best balance for long chats)
# memory = ConversationSummaryBufferMemory(llm=llm, max_token_limit=100)

conversation = ConversationChain(llm=llm, memory=memory, verbose=True)

conversation.predict(input="Hi, my name is Sudhakar and I am learning LLMOps on GCP.")
conversation.predict(input="What am I learning?")
# -> "You are learning LLMOps on GCP, Sudhakar!"

# Inspect stored memory
print(memory.buffer)
```

*(Note: Other specialized memory types mentioned in the course include **Vector Data Memory** for retrieving relevant past facts via embeddings, and **Entity Memory** for tracking specific people/objects.)*

---

## Modern Production Approach: LangGraph Checkpointers
In modern LangChain, legacy `ConversationChain` and `ConversationBufferMemory` have been superseded by **LangGraph Persistence (Checkpointers)** — which handles multi-user sessions (`thread_id`), database persistence (PostgreSQL/SQLite/Redis), and message trimming cleanly:

```python
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, MessagesState, START
from langchain_openai import ChatOpenAI

model = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)

def call_model(state: MessagesState):
    response = model.invoke(state["messages"])
    return {"messages": [response]}

builder = StateGraph(MessagesState)
builder.add_node("model", call_model)
builder.add_edge(START, "model")

# In production, swap InMemorySaver() with PostgresSaver (e.g., Cloud SQL / Neon)
graph = builder.compile(checkpointer=InMemorySaver())

# Each user/chat gets its own isolated thread_id
config = {"configurable": {"thread_id": "user-123-session-1"}}

graph.invoke({"messages": [("human", "Hi, my name is Sudhakar.")]}, config)
result = graph.invoke({"messages": [("human", "What is my name?")]}, config)
print(result["messages"][-1].content)  # "Your name is Sudhakar."
```

---

## Key Takeaways
- LLMs are **stateless** — "memory" is always an application-layer pattern that feeds prior context back into each prompt.
- Always bound your memory size in production (using **windowing**, **token limits**, or **summarization**) to avoid rising token bills and context overflow.
- Learn the 4 course memory strategies to understand the **concepts**, and use **LangGraph Checkpointers** (backed by Postgres/Redis) when deploying real multi-user apps on GCP.
