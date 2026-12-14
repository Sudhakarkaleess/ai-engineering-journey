# Module 5: Memory (Legacy → Course → Modern)

[← Previous: Output Parsers](./04-output-parsers.md) | [Index](./README.md) | [Next: Chains →](./06-chains.md)

---

## 1. The Legacy Issue: LLMs Are Completely Stateless
Every LLM API call is **stateless** — the model has zero memory of previous turns unless you explicitly send prior messages back with every request.

```python
# Legacy / Raw API without memory management
chat.invoke("Hi, my name is Andrew")  # -> "Hello Andrew!"
chat.invoke("What is 1+1?")           # -> "2"
chat.invoke("What is my name?")       # -> "I don't know your name."
```

**Why naive manual `messages = []` lists break in production:**
1. **Unbounded token cost:** Resending the entire chat history on every turn grows cost quadratically.
2. **Context window overflow:** Long chats eventually crash when exceeding model token limits.
3. **No built-in compression:** Summarizing older turns while keeping recent messages verbatim requires custom logic.
4. **No multi-user persistence:** Real web apps (FastAPI / Cloud Run) need separate, database-backed chat threads per user (`thread_id`).

---

## 2. Classic LangChain (2023 Course Examples — All 4 Memory Types)

The DeepLearning.AI notebook demonstrates 4 memory classes with `ConversationChain`:

### A. `ConversationBufferMemory` (Full Verbatim History)
Stores **every** turn in full. You can inspect it with `memory.buffer` or `memory.load_memory_variables({})`, and manually inject turns with `memory.save_context(...)`.

```python
# CLASSIC LANGCHAIN (Course Notebook)
from langchain.chat_models import ChatOpenAI
from langchain.chains import ConversationChain
from langchain.memory import ConversationBufferMemory

llm = ChatOpenAI(temperature=0.0, model="gpt-3.5-turbo")
memory = ConversationBufferMemory()
conversation = ConversationChain(llm=llm, memory=memory, verbose=True)

conversation.predict(input="Hi, my name is Andrew")
conversation.predict(input="What is 1+1?")
conversation.predict(input="What is my name?")  # Remembers "Andrew"!

print(memory.buffer)
print(memory.load_memory_variables({}))

# Manually adding turns to memory
memory = ConversationBufferMemory()
memory.save_context({"input": "Hi"}, {"output": "What's up"})
memory.save_context({"input": "Not much, just hanging"}, {"output": "Cool"})
print(memory.load_memory_variables({}))
```

### B. `ConversationBufferWindowMemory` (Sliding Window of Last `k` Turns)
Keeps only the last `k` human/AI exchanges to cap token growth:

```python
# CLASSIC LANGCHAIN (Course Notebook)
from langchain.memory import ConversationBufferWindowMemory

memory = ConversationBufferWindowMemory(k=1)
memory.save_context({"input": "Hi"}, {"output": "What's up"})
memory.save_context({"input": "Not much, just hanging"}, {"output": "Cool"})
print(memory.load_memory_variables({}))  # Only keeps "Not much, just hanging" / "Cool"

# Inside ConversationChain with k=1:
memory = ConversationBufferWindowMemory(k=1)
conversation = ConversationChain(llm=llm, memory=memory, verbose=False)

conversation.predict(input="Hi, my name is Andrew")
conversation.predict(input="What is 1+1?")
conversation.predict(input="What is my name?")  # FORGETS "Andrew" because k=1 only kept "1+1"!
```

### C. `ConversationTokenBufferMemory` (Strict Token Budget)
Limits memory by **exact token count** (requires `tiktoken`) rather than number of turns:

```python
# CLASSIC LANGCHAIN (Course Notebook)
from langchain.memory import ConversationTokenBufferMemory

llm = ChatOpenAI(temperature=0.0, model="gpt-3.5-turbo")
memory = ConversationTokenBufferMemory(llm=llm, max_token_limit=50)

memory.save_context({"input": "AI is what?!"}, {"output": "Amazing!"})
memory.save_context({"input": "Backpropagation is what?"}, {"output": "Beautiful!"})
memory.save_context({"input": "Chatbots are what?"}, {"output": "Charming!"})

print(memory.load_memory_variables({}))  # Drops oldest turns to stay <= 50 tokens
```

### D. `ConversationSummaryBufferMemory` (Recent Verbatim + Summarized Older Turns)
Keeps recent messages verbatim up to `max_token_limit` and uses an LLM to **summarize** older messages so key facts aren't lost:

```python
# CLASSIC LANGCHAIN (Course Notebook)
from langchain.memory import ConversationSummaryBufferMemory

schedule = (
    "There is a meeting at 8am with your product team. "
    "You will need your powerpoint presentation prepared. "
    "9am-12pm have time to work on your LangChain project which will go quickly "
    "because Langchain is such a powerful tool. "
    "At Noon, lunch at the italian restaurant with a customer who is driving "
    "from over an hour away to meet you to understand the latest in AI. "
    "Be sure to bring your laptop to show the latest LLM demo."
)

memory = ConversationSummaryBufferMemory(llm=llm, max_token_limit=100)
memory.save_context({"input": "Hello"}, {"output": "What's up"})
memory.save_context({"input": "Not much, just hanging"}, {"output": "Cool"})
memory.save_context({"input": "What is on the schedule today?"}, {"output": schedule})

print(memory.load_memory_variables({}))  # System summary of the schedule!

conversation = ConversationChain(llm=llm, memory=memory, verbose=True)
conversation.predict(input="What would be a good demo to show?")
# -> Uses the summarized schedule to recommend an LLM/LangChain demo for the Italian restaurant lunch!
print(memory.load_memory_variables({}))
```

---

## 3. Modern Production LangChain (Current Standard: LangGraph + `trim_messages`)

In modern LangChain, `ConversationChain` and `Conversation*Memory` classes are **deprecated** because they couldn't cleanly handle multi-user sessions, async streaming, or database persistence.

Today, production apps use **LangGraph Checkpointers** (backed by `InMemorySaver` for dev or `PostgresSaver` / Redis in GCP Cloud SQL) + **`trim_messages`** (modern replacement for Window/Token Buffer Memory) or a **summary node** (modern replacement for Summary Buffer Memory):

```python
# MODERN PRODUCTION (LangGraph Checkpointer + trim_messages)
from langchain_core.messages import trim_messages
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, MessagesState, START

model = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)

# Modern equivalent of ConversationTokenBufferMemory / WindowMemory
trimmer = trim_messages(
    max_tokens=150,
    strategy="last",
    token_counter=model,
    include_system=True,
    allow_partial=False,
)

def call_model(state: MessagesState):
    trimmed_messages = trimmer.invoke(state["messages"])
    response = model.invoke(trimmed_messages)
    return {"messages": [response]}

builder = StateGraph(MessagesState)
builder.add_node("model", call_model)
builder.add_edge(START, "model")

# Swap InMemorySaver() with PostgresSaver (Cloud SQL / Neon) in production
app = builder.compile(checkpointer=InMemorySaver())

# Multi-user session isolation via thread_id
config = {"configurable": {"thread_id": "andrew-session-1"}}

app.invoke({"messages": [("human", "Hi, my name is Andrew")]}, config)
app.invoke({"messages": [("human", "What is 1+1?")]}, config)
res = app.invoke({"messages": [("human", "What is my name?")]}, config)
print(res["messages"][-1].content)  # "Your name is Andrew."
```

---

## Evolution Summary: Classic vs. Modern Memory

| Course Memory Class (2023) | Modern Production Equivalent (Current) |
|---|---|
| `ConversationChain` + `ConversationBufferMemory` | **LangGraph `StateGraph(MessagesState)` + Checkpointer** (`InMemorySaver` / `PostgresSaver`) |
| `ConversationBufferWindowMemory(k=...)` | `trim_messages(..., max_tokens=k, token_counter=len)` |
| `ConversationTokenBufferMemory(max_token_limit=...)` | `trim_messages(..., max_tokens=..., token_counter=model)` |
| `ConversationSummaryBufferMemory` | **LangGraph Summarization Node** (stores running `summary` in graph state when messages exceed threshold) |
| Single global `memory` object | Isolated multi-user sessions via **`config={"configurable": {"thread_id": "..."}}`** |
