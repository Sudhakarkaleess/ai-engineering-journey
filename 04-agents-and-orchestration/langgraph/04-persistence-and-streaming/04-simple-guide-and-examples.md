# Session 4: Persistence & Streaming — Simple Guide & Modern Examples

[← Previous: Session 3](../03-agentic-search/03-simple-guide-and-examples.md) | [LangGraph Index](../README.md) | [Original Notebook](./Lesson_4_Student.md)

---

## 1. Simple Explanation: Two Big Production Features

### A. Persistence (Checkpointers + `thread_id`)
Think of a **Checkpointer** as an automatic **"Save Game"** button after every single step (node) in your LangGraph flowchart:
- Every user/chat gets a unique **`thread_id`** (e.g., `thread_id="1"` vs `thread_id="2"`).
- When `thread_id="1"` asks:
  1. *"What is the weather in SF?"* → saved under Thread 1
  2. *"What about in LA?"* → saved under Thread 1
  3. *"Which one is warmer?"* → LangGraph loads Thread 1's saved state, so the agent knows you mean **SF vs. LA**!
- When **`thread_id="2"`** asks *"Which one is warmer?"* → Thread 2 has an **empty save slot**, so the agent asks *"Which two places are you comparing?"* (zero memory leakage between users!).

### B. Streaming (Two Levels)
Without streaming, users stare at a blank spinner for 5–15 seconds while the agent searches tools and writes the full answer. LangGraph supports **2 levels of streaming**:
1. **Node/Step Streaming (`.stream()`):** Emits an event each time a node finishes (`llm` → `tools` → `llm`). Great for showing *"Searching weather..."* status indicators.
2. **Token Streaming (`stream_mode="messages"`):** Emits **each word/token** live as the LLM generates it — just like ChatGPT/Gemini UIs!

---

## 2. What Changed in Modern LangGraph? (Course vs. Current Production)

| Course Notebook (2024) | Modern Production LangGraph (Current) |
|---|---|
| `SqliteSaver.from_conn_string(":memory:")` directly | Use **`InMemorySaver()`** for quick dev, or **`with SqliteSaver.from_conn_string("app.db") as memory:`** (context manager in `langgraph-checkpoint-sqlite`) |
| SQLite only | **`PostgresSaver`** (`langgraph-checkpoint-postgres`) backed by **GCP Cloud SQL / Neon** for multi-instance Cloud Run production! |
| `astream_events(..., version="v1")` (verbose event filtering) | **`graph.stream(..., stream_mode="messages")`** — 3 lines of clean code for live token streaming! |

---

## 3. Our Custom Simple Example: Multi-Thread Streaming GCP Assistant (Vertex AI Gemini)

This modern example demonstrates **both Persistence (`thread_id`) and Live Token Streaming (`stream_mode="messages"`)** using **Vertex AI Gemini**:

```python
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain_google_vertexai import ChatVertexAI
# Or OpenAI: from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import InMemorySaver

@tool
def get_city_temp(city: str) -> str:
    """Get current temperature for a city."""
    temps = {"san francisco": "61°F", "los angeles": "74°F", "bengaluru": "79°F"}
    return f"{city}: {temps.get(city.lower(), '70°F')}"

tools = [get_city_temp]
model = ChatVertexAI(model="gemini-2.5-flash", temperature=0.0).bind_tools(tools)

def call_model(state: MessagesState):
    return {"messages": [model.invoke(state["messages"])]}

builder = StateGraph(MessagesState)
builder.add_node("llm", call_model)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "llm")
builder.add_conditional_edges("llm", tools_condition)
builder.add_edge("tools", "llm")

# Dev: InMemorySaver() | Production on Cloud Run: PostgresSaver (Cloud SQL / Neon)
agent = builder.compile(checkpointer=InMemorySaver())

# Helper to stream tokens cleanly using modern stream_mode="messages"
def ask_streaming(question: str, thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}
    print(f"\n[Thread {thread_id}] User: {question}\n[Thread {thread_id}] AI: ", end="")
    for msg_chunk, metadata in agent.stream(
        {"messages": [HumanMessage(content=question)]},
        config=config,
        stream_mode="messages",
    ):
        # Print only text tokens coming from the "llm" node (skip tool outputs)
        if metadata["langgraph_node"] == "llm" and msg_chunk.content:
            print(msg_chunk.content, end="", flush=True)
    print()

# --- Persistence Demo across 2 Threads ---
ask_streaming("What is the temperature in San Francisco?", thread_id="user-1")
ask_streaming("What about Bengaluru?", thread_id="user-1")
ask_streaming("Which one is warmer?", thread_id="user-1")   # Remembers SF & Bengaluru!
ask_streaming("Which one is warmer?", thread_id="user-2")   # Brand-new thread — no memory of user-1!
```

### Sample Execution Flow & Output
```text
[Thread user-1] User: What is the temperature in San Francisco?
  -> (llm calls get_city_temp("San Francisco") -> returns "San Francisco: 61°F" -> saved to Thread user-1)
[Thread user-1] AI: The current temperature in San Francisco is 61°F.

[Thread user-1] User: What about Bengaluru?
  -> (llm calls get_city_temp("Bengaluru") -> returns "Bengaluru: 79°F" -> saved to Thread user-1)
[Thread user-1] AI: The current temperature in Bengaluru is 79°F.

[Thread user-1] User: Which one is warmer?
  -> (Checkpointer loads Thread user-1 history: SF=61°F, Bengaluru=79°F -> no tool call needed!)
[Thread user-1] AI: Bengaluru is warmer at 79°F compared to San Francisco at 61°F.

[Thread user-2] User: Which one is warmer?
  -> (Checkpointer finds empty history for Thread user-2!)
[Thread user-2] AI: Could you let me know which two cities or items you'd like me to compare?
```

---

## Key Takeaways
- **Checkpointer = Memory + Fault Tolerance + Time Travel** (you'll use this same checkpointer in Session 5 for Human-in-the-Loop interrupts!).
- Always pass **`config={"configurable": {"thread_id": "..."}}`** so every user gets their own isolated conversation.
- Use **`stream_mode="messages"`** for simple live token streaming (much cleaner than legacy `astream_events(version="v1")`), and **`PostgresSaver`** when deploying stateless containers on **Google Cloud Run**.
