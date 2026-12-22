# Namaste Eats LangChain Demo (Python Port of `akshaymarch7/ai-agents`)

Python conversion of [akshaymarch7/ai-agents (`langchain/`)](https://github.com/akshaymarch7/ai-agents/tree/main/langchain) preserving the original folder structure.

## Folder Structure (JS → Python Mapping)

```text
akshay_demo/
├── langchain/
│   ├── model.py       # model.js    — ChatOpenAI (or ChatVertexAI) + bind_tools()
│   ├── tools.py       # tools.js    — @tool definitions (menuTool, stockTool) with Pydantic schema
│   ├── run_tool.py    # runTool.js  — Manual tool dispatcher returning ToolMessage
│   ├── chat.py        # chat.js     — Manual single-turn tool-calling flow
│   └── agent.py       # agent.js    — Full multi-step agent using langchain.agents.create_agent
├── src/
│   ├── menu.py        # menu.js     — Fetches http://127.0.0.1:3000/menu.json (auto-falls back to public/menu.json)
│   └── stock.py       # stock.js    — Fetches http://127.0.0.1:3000/stock.json (auto-falls back to public/stock.json)
├── public/
│   ├── menu.json      # Namaste Eats menu (Paneer roll, Veg wrap, Masala dosa)
│   └── stock.json     # Real-time stock counts per item ID
└── requirements.txt
```

## How the Files Connect (Two Approaches)

> See [architecture-and-flow.md](./architecture-and-flow.md) for Mermaid diagrams and a detailed step-by-step trace of both approaches.

This demo intentionally shows **2 approaches** to building the same Namaste Eats assistant — first manually (to understand what happens under the hood), then with an autonomous agent:

### Approach 1: Manual Tool Calling (`chat.py`)
You manually wire the model, check `tool_calls`, execute 1 tool via `run_tool.py`, and send the result back to the LLM:

```text
chat.py (entry point)
 ├──► model.py ──────► tools.py ──► src/menu.py  ──► public/menu.json
 │     (bind_tools)                  src/stock.py ──► public/stock.json
 └──► run_tool.py ───► tools.py
       (manual dispatch)
```

- **Flow:** `User Question → model_with_tools.invoke() → if tool_calls: run_tool(calls[0]) → model_with_tools.invoke() → Final Answer`
- **Limitation:** Only runs **1 tool hop**. If a question needs `menuTool` *first* (to find `id="P01"`) and then `stockTool("P01")` *second*, `chat.py` cannot loop on its own.

---

### Approach 2: Autonomous Agent Loop (`agent.py`)
`create_agent(...)` replaces `model.py`, `run_tool.py`, and the manual `if/else` in `chat.py` — it binds tools, executes them, and **loops automatically** until the final answer is ready (up to `recursion_limit=20`):

```text
agent.py (entry point — uses create_agent)
 └──► tools.py ──► src/menu.py  ──► public/menu.json
                   src/stock.py ──► public/stock.json

(model.py and run_tool.py are NOT needed in Approach 2!)
```

- **Flow:** `User Question → LLM → menuTool → LLM → stockTool("P01") → LLM → Final Answer`

| Aspect | Approach 1 (`chat.py`) | Approach 2 (`agent.py`) |
|---|---|---|
| **Files used** | `chat.py` + `model.py` + `run_tool.py` + `tools.py` + `src/*` | `agent.py` + `tools.py` + `src/*` |
| **Tool execution** | Manual (`run_tool(calls[0])`) | Automatic inside `create_agent` |
| **Multi-step questions** *(menu → stock)* | ❌ Stops after 1 tool call | ✅ Loops automatically (`recursion_limit=20`) |
| **Purpose** | Learning how tool calling works under the hood | Real production agent pattern |

## How to Run

```bash
cd akshay_demo
pip install -r requirements.txt

# Set your API key in .env (OPENAI_API_KEY=sk-...)
# Option 1: Manual single-turn tool call
python langchain/chat.py "What is the price of Paneer Roll?"

# Option 2: Autonomous multi-step agent (handles menu lookup -> stock lookup automatically!)
python langchain/agent.py "Is Paneer Roll available right now and what is its price?"
```

*(Optional: If you want to mirror Akshay's HTTP fetch on port 3000, run `python -m http.server 3000 --directory public` in another terminal — otherwise `src/menu.py` and `src/stock.py` automatically fall back to reading `public/*.json` locally.)*

## Sample Execution Output (`agent.py`)
```text
human Is Paneer Roll available right now and what is its price?

{'name': 'menuTool', 'args': {}, 'id': 'call_01', 'type': 'tool_call'}

tool menuTool [{'id': 'P01', 'name': 'Paneer roll', 'pricePaise': 22000}, ...]

{'name': 'stockTool', 'args': {'item_id': 'P01'}, 'id': 'call_02', 'type': 'tool_call'}

tool stockTool 2

ai Yes! Paneer Roll is currently available (2 left in stock) and costs ₹220 (22,000 paise).
```
