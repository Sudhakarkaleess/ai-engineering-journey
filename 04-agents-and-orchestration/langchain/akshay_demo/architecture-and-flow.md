# Namaste Eats Demo — Architecture & File Call Flow

This guide explains how every file in `akshay_demo/` connects across the **two approaches** (`chat.py` vs. `agent.py`) and why Approach 2 (`create_agent`) is needed for multi-step questions.

---

## Approach 1: Manual Tool Calling (`chat.py`)

In Approach 1, **you manually orchestrate every step** — binding tools (`model.py`), checking `response.tool_calls`, invoking one tool (`run_tool.py`), and sending the result back to the LLM.

```mermaid
flowchart LR
    U["User Question"] --> C["langchain/chat.py"]
    C --> M["langchain/model.py<br/>(ChatOpenAI + bind_tools)"]
    C --> R["langchain/run_tool.py<br/>(manual if/else dispatch)"]
    M --> T["langchain/tools.py<br/>(menuTool, stockTool)"]
    R --> T
    T --> SM["src/menu.py"] --> PM["public/menu.json"]
    T --> SS["src/stock.py"] --> PS["public/stock.json"]
```

### Step-by-Step Execution (`chat.py`)
1. `chat.py` imports `model_with_tools` from `model.py` and `run_tool` from `run_tool.py`.
2. Sends `[system_prompt, user_question]` to `model_with_tools.invoke(messages)`.
3. Checks `response.tool_calls`:
   - If empty → prints `response.content` directly.
   - If present → executes **only `calls[0]`** via `run_tool(calls[0])`, appends `[response, tool_result]`, and calls `model_with_tools.invoke(...)` one final time.

### Why Approach 1 Breaks on Multi-Step Questions
Suppose a user asks: **"Is Paneer Roll available right now and what is its price?"**
1. Turn 1: LLM calls `menuTool()` → gets `[{"id": "P01", "name": "Paneer roll", "pricePaise": 22000}, ...]`.
2. Turn 2: Now LLM knows Paneer Roll's ID is `"P01"` and wants to call `stockTool(item_id="P01")`.
3. **Problem:** `chat.py` has **no loop** — it already made its 2nd LLM call and stops!

---

## Approach 2: Autonomous Agent Loop (`agent.py`)

In Approach 2, LangChain's `create_agent(...)` **replaces `model.py`, `run_tool.py`, and the manual `if/else` in `chat.py`**. It automatically binds tools, executes them, and loops until the LLM produces a final answer (up to `recursion_limit=20`).

```mermaid
flowchart LR
    U["User Question"] --> A["langchain/agent.py<br/>(create_agent loop)"]
    A --> T["langchain/tools.py<br/>(menuTool, stockTool)"]
    T --> SM["src/menu.py"] --> PM["public/menu.json"]
    T --> SS["src/stock.py"] --> PS["public/stock.json"]
```

*(Notice: `model.py` and `run_tool.py` are **not imported or needed** in Approach 2!)*

### Step-by-Step Execution (`agent.py`)
For the same multi-step question **"Is Paneer Roll available right now and what is its price?"**:
1. **LLM (Turn 1):** Calls `menuTool()`.
2. **Tool Execution:** `tools.py` → `src/menu.py` → `public/menu.json` returns `id: "P01"`, `pricePaise: 22000`.
3. **LLM (Turn 2):** Sees `"P01"`, automatically loops and calls `stockTool(item_id="P01")`.
4. **Tool Execution:** `tools.py` → `src/stock.py` → `public/stock.json` returns `2`.
5. **LLM (Turn 3):** No more tools needed → outputs final answer: *"Yes! Paneer Roll is available (2 in stock) and costs ₹220."*

---

## Side-by-Side Comparison

| Dimension | Approach 1 (`chat.py`) | Approach 2 (`agent.py`) |
|---|---|---|
| **Entry point** | `python langchain/chat.py` | `python langchain/agent.py` |
| **Files involved** | `chat.py` → `model.py`, `run_tool.py`, `tools.py`, `src/*`, `public/*` | `agent.py` → `tools.py`, `src/*`, `public/*` |
| **Model + tool binding** | Manual (`model.bind_tools(...)` in `model.py`) | Automatic inside `create_agent(...)` |
| **Tool dispatching** | Manual `if/elif` in `run_tool.py` | Automatic inside `create_agent(...)` |
| **Multi-step looping** | ❌ Single tool hop only | ✅ Loops automatically (`recursion_limit=20`) |
| **Best for** | Understanding tool calling under the hood | Real production AI agents |
