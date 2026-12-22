# Namaste Eats LangChain Demo (Python Port of `akshaymarch7/ai-agents`)

Python conversion of [akshaymarch7/ai-agents (`langchain/`)](https://github.com/akshaymarch7/ai-agents/tree/main/langchain), cleanly split into **two separate folders** — one for **Approach 1 (Manual Tool Calling)** and one for **Approach 2 (Autonomous Agent Loop)** — sharing the same `src/` helpers and `public/` data.

> See [architecture-and-flow.md](./architecture-and-flow.md) for Mermaid diagrams and a detailed step-by-step trace of both approaches.

## Folder Structure

```text
akshay_demo/
├── 01-manual-tool-calling/     # Approach 1: Manual tool binding & single-turn dispatch
│   ├── model.py                # ChatOpenAI (or ChatVertexAI) + bind_tools()
│   ├── tools.py                # @tool definitions (menuTool, stockTool)
│   ├── run_tool.py             # Manual if/else tool dispatcher
│   └── chat.py                 # Entry point (1 tool hop only)
│
├── 02-autonomous-agent/        # Approach 2: Autonomous multi-step agent (create_agent)
│   ├── tools.py                # @tool definitions (menuTool, stockTool)
│   └── agent.py                # Entry point (loops automatically — no model.py or run_tool.py needed!)
│
├── src/                        # Shared data helpers
│   ├── menu.py                 # Fetches http://127.0.0.1:3000/menu.json (auto-fallback to public/menu.json)
│   └── stock.py                # Fetches http://127.0.0.1:3000/stock.json (auto-fallback to public/stock.json)
│
├── public/                     # Shared Namaste Eats data
│   ├── menu.json               # Paneer roll (P01), Veg wrap (V02), Masala dosa (D03)
│   └── stock.json              # Real-time stock counts
│
├── .env.example
├── requirements.txt
└── architecture-and-flow.md
```

## How to Run

```bash
cd akshay_demo
pip install -r requirements.txt
cp .env.example .env  # Add your OPENAI_API_KEY

# Approach 1: Manual single-turn tool calling
python 01-manual-tool-calling/chat.py "What is the price of Paneer Roll?"

# Approach 2: Autonomous multi-step agent (handles menu -> stock automatically!)
python 02-autonomous-agent/agent.py "Is Paneer Roll available right now and what is its price?"
```

*(Optional: To mirror Akshay's HTTP server on port 3000, run `python -m http.server 3000 --directory public` in another terminal — otherwise `src/menu.py` and `src/stock.py` automatically read `public/*.json` locally.)*
