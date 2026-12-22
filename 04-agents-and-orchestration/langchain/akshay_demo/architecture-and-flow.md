# Namaste Eats Demo — Architecture & File Call Flow

This guide explains how the two separated folders (`01-manual-tool-calling/` vs. `02-autonomous-agent/`) work and why Approach 2 (`create_agent`) eliminates manual glue code.

---

## Folder 1: `01-manual-tool-calling/` (Approach 1 — Manual Wiring)

Requires **4 files** (`chat.py`, `model.py`, `run_tool.py`, `tools.py`) because **you manually orchestrate every step**.

```mermaid
flowchart LR
    U["User Question"] --> C["01-manual-tool-calling/chat.py"]
    C --> M["01-manual-tool-calling/model.py<br/>(ChatOpenAI + bind_tools)"]
    C --> R["01-manual-tool-calling/run_tool.py<br/>(manual if/else dispatch)"]
    M --> T["01-manual-tool-calling/tools.py<br/>(menuTool, stockTool)"]
    R --> T
    T --> SM["src/menu.py"] --> PM["public/menu.json"]
    T --> SS["src/stock.py"] --> PS["public/stock.json"]
```

### Why Approach 1 Breaks on Multi-Step Questions
Suppose a user asks: **"Is Paneer Roll available right now and what is its price?"**
1. Turn 1: LLM calls `menuTool()` → gets `[{"id": "P01", "name": "Paneer roll", "pricePaise": 22000}, ...]`.
2. Turn 2: Now LLM knows Paneer Roll's ID is `"P01"` and wants to call `stockTool(item_id="P01")`.
3. **Problem:** `chat.py` has **no loop** — it already made its 2nd LLM call and stops!

---

## Folder 2: `02-autonomous-agent/` (Approach 2 — Autonomous Agent Loop)

Requires **only 2 files** (`agent.py`, `tools.py`). LangChain's `create_agent(...)` replaces `model.py`, `run_tool.py`, and the manual `if/else` in `chat.py`, looping automatically up to `recursion_limit=20`.

```mermaid
flowchart LR
    U["User Question"] --> A["02-autonomous-agent/agent.py<br/>(create_agent loop)"]
    A --> T["02-autonomous-agent/tools.py<br/>(menuTool, stockTool)"]
    T --> SM["src/menu.py"] --> PM["public/menu.json"]
    T --> SS["src/stock.py"] --> PS["public/stock.json"]
```

### Step-by-Step Execution (`02-autonomous-agent/agent.py`)
For **"Is Paneer Roll available right now and what is its price?"**:
1. **LLM (Turn 1):** Calls `menuTool()`.
2. **Tool Execution:** `tools.py` → `src/menu.py` → `public/menu.json` returns `id: "P01"`, `pricePaise: 22000`.
3. **LLM (Turn 2):** Sees `"P01"`, automatically loops and calls `stockTool(item_id="P01")`.
4. **Tool Execution:** `tools.py` → `src/stock.py` → `public/stock.json` returns `2`.
5. **LLM (Turn 3):** No more tools needed → outputs final answer: *"Yes! Paneer Roll is available (2 in stock) and costs ₹220."*

---

## Side-by-Side Comparison

| Dimension | `01-manual-tool-calling/` | `02-autonomous-agent/` |
|---|---|---|
| **Run command** | `python 01-manual-tool-calling/chat.py` | `python 02-autonomous-agent/agent.py` |
| **Files in folder** | `chat.py`, `model.py`, `run_tool.py`, `tools.py` (4 files) | `agent.py`, `tools.py` (2 files) |
| **Model + tool binding** | Manual (`model.bind_tools(...)`) | Automatic inside `create_agent(...)` |
| **Tool dispatching** | Manual `if/elif` in `run_tool.py` | Automatic inside `create_agent(...)` |
| **Multi-step looping** | ❌ Single tool hop only | ✅ Loops automatically (`recursion_limit=20`) |
