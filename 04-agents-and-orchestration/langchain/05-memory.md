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
4. **No multi-user isolation:** Real web apps (FastAPI / Cloud Run) need separate, database-backed chat threads per user (`thread_id`).

---

## 2. Classic LangChain (2023 Course Examples — All 4 Memory Types)

The DeepLearning.AI notebook demonstrates 4 memory classes with `ConversationChain`:

### A. `ConversationBufferMemory` (Full Verbatim History)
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

**Sample Execution Output:**
```text
# Turn 1 -> "Hello Andrew! It's nice to meet you. How can I help you today?"
# Turn 2 -> "1+1 is 2."
# Turn 3 -> "Your name is Andrew."

# print(memory.buffer):
Human: Hi, my name is Andrew
AI: Hello Andrew! It's nice to meet you. How can I help you today?
Human: What is 1+1?
AI: 1+1 is 2.
Human: What is my name?
AI: Your name is Andrew.

# After manual save_context() calls -> memory.load_memory_variables({}):
{'history': "Human: Hi\nAI: What's up\nHuman: Not much, just hanging\nAI: Cool"}
```

### B. `ConversationBufferWindowMemory` (Sliding Window of Last `k` Turns)
```python
# CLASSIC LANGCHAIN (Course Notebook)
from langchain.memory import ConversationBufferWindowMemory

memory = ConversationBufferWindowMemory(k=1)
memory.save_context({"input": "Hi"}, {"output": "What's up"})
memory.save_context({"input": "Not much, just hanging"}, {"output": "Cool"})
print(memory.load_memory_variables({}))  # Only keeps "Not much, just hanging" / "Cool"

memory = ConversationBufferWindowMemory(k=1)
conversation = ConversationChain(llm=llm, memory=memory, verbose=False)

conversation.predict(input="Hi, my name is Andrew")
conversation.predict(input="What is 1+1?")
conversation.predict(input="What is my name?")  # FORGETS "Andrew" because k=1 only kept "1+1"!
```

**Sample Execution Output (`k=1` Sliding Window):**
```text
# Manual save_context with k=1 -> memory.load_memory_variables({}):
{'history': 'Human: Not much, just hanging\nAI: Cool'}   # "Hi / What's up" was dropped!

# ConversationChain with k=1:
# Turn 1 ("Hi, my name is Andrew") -> "Hello Andrew! Nice to meet you."
# Turn 2 ("What is 1+1?")          -> "1+1 is 2."
# Turn 3 ("What is my name?")      -> "I'm sorry, I don't have access to that information."
# (Why? Because k=1 only passed Turn 2 ["What is 1+1?" / "2"] into Turn 3!)
```

### C. `ConversationTokenBufferMemory` (Strict Token Budget)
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

**Sample Execution Output (`max_token_limit=50`):**
```text
# Oldest turn ("AI is what?! / Amazing!") was evicted to stay within 50 tokens:
{'history': 'AI: Beautiful!\nHuman: Chatbots are what?\nAI: Charming!'}
```

### D. `ConversationSummaryBufferMemory` (Recent Verbatim + Summarized Older Turns)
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

conversation = ConversationChain(llm=llm, memory=memory, verbose=True)
conversation.predict(input="What would be a good demo to show?")
# -> Uses the summarized schedule to recommend an LLM/LangChain demo for the Italian restaurant lunch!
print(memory.load_memory_variables({}))
```

**Sample Execution Output (`max_token_limit=100` with Auto-Summarization):**
```text
# Before Turn 4 -> memory.load_memory_variables({}):
{
  'history': 'System: The human and AI exchange greetings. The human asks about the schedule for the day. '
             'The AI informs the human of an 8am product team meeting needing a PowerPoint, '
             '9am-12pm work on the LangChain project, and a Noon lunch at an Italian restaurant with a customer '
             'interested in AI, reminding them to bring a laptop for the latest LLM demo.'
}

# Turn 4 ("What would be a good demo to show?"):
"A live LangChain demo showing how LLMs can automate document Q&A or customer support workflows would be ideal for your lunch meeting with the customer."

# After Turn 4 -> memory.load_memory_variables({}) automatically incorporates the new turn into the running summary!
```

---

## 3. Modern Production LangChain: LangGraph Checkpointers + `trim_messages`

In modern LangChain, `ConversationChain` and `Conversation*Memory` classes are **deprecated** because they couldn't cleanly handle multi-user sessions, async streaming, or database persistence.

### Our Custom Teaching Example: Multi-User GCP Cloud Assistant (Vertex AI Gemini + LangGraph)
Notice how two different users (`user-sudhakar` and `user-priya`) chat with the **same** deployed Cloud Run app without ever leaking each other's conversation history — while `trim_messages` caps token costs:

```python
# MODERN PRODUCTION (GCP Vertex AI Gemini + LangGraph Checkpointer + trim_messages)
from langchain_core.messages import trim_messages
from langchain_google_vertexai import ChatVertexAI
# Or OpenAI: from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, MessagesState, START

model = ChatVertexAI(model="gemini-2.5-flash", temperature=0.0)

# Modern replacement for WindowMemory / TokenBufferMemory
trimmer = trim_messages(
    max_tokens=200,
    strategy="last",
    token_counter=model,
    include_system=True,
    allow_partial=False,
)

def call_model(state: MessagesState):
    trimmed = trimmer.invoke(state["messages"])
    response = model.invoke(trimmed)
    return {"messages": [response]}

builder = StateGraph(MessagesState)
builder.add_node("model", call_model)
builder.add_edge(START, "model")

# Dev: InMemorySaver() | Production on GCP: PostgresSaver (Cloud SQL / Neon)
app = builder.compile(checkpointer=InMemorySaver())

# Session 1: Sudhakar's isolated thread
sudhakar_cfg = {"configurable": {"thread_id": "user-sudhakar-01"}}
app.invoke({"messages": [("human", "Hi, I'm Sudhakar and I'm deploying RAG on Cloud Run.")]}, sudhakar_cfg)

# Session 2: Priya's isolated thread (runs concurrently on the same server!)
priya_cfg = {"configurable": {"thread_id": "user-priya-01"}}
app.invoke({"messages": [("human", "Hi, I'm Priya and I'm writing BigQuery SQL pipelines.")]}, priya_cfg)

# Each user gets ONLY their own memory back!
res1 = app.invoke({"messages": [("human", "What am I working on?")]}, sudhakar_cfg)
res2 = app.invoke({"messages": [("human", "What am I working on?")]}, priya_cfg)

print("Sudhakar:", res1["messages"][-1].content)
print("Priya:", res2["messages"][-1].content)
```

**Sample Execution Flow & Output (Multi-User Isolation):**
```text
Thread [user-sudhakar-01] -> Checkpointer loads ONLY Sudhakar's history -> trimmer caps to <= 200 tokens -> Gemini responds
Thread [user-priya-01]    -> Checkpointer loads ONLY Priya's history    -> trimmer caps to <= 200 tokens -> Gemini responds

Sudhakar: You mentioned you are deploying a RAG application on Google Cloud Run.
Priya:    You mentioned you are writing BigQuery SQL pipelines.
```

---

## Evolution Summary: Classic vs. Modern Memory

| Course Memory Class (2023) | Modern Production Equivalent (Current) |
|---|---|
| `ConversationChain` + `ConversationBufferMemory` | **LangGraph `StateGraph(MessagesState)` + Checkpointer** (`InMemorySaver` / `PostgresSaver`) |
| `ConversationBufferWindowMemory(k=...)` | `trim_messages(..., max_tokens=k, token_counter=len)` |
| `ConversationTokenBufferMemory(max_token_limit=...)` | `trim_messages(..., max_tokens=..., token_counter=model)` |
| `ConversationSummaryBufferMemory` | **LangGraph Summarization Node** (compresses older messages into a `summary` state field) |
| Single global `memory` object | Isolated multi-user sessions via **`config={"configurable": {"thread_id": "..."}}`** |
