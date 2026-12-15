# Session 2: LangGraph Components — Simple Guide & Modern Examples

[← LangGraph Index](../README.md) | [Original Notebook](./Lesson_2_Student.md) | [Next: Session 3 →](../03-agentic-search/03-simple-guide-and-examples.md)

---

## 1. Simple Explanation (Why LangGraph Beats Lesson 1's Raw Loop)

In **Lesson 1**, we built an agent using a manual `while` loop + regex (`^Action: (\w+): (.*)$`) + `eval()`. That breaks easily in production if the LLM formats text slightly differently or needs to call multiple tools.

**LangGraph** turns an AI Agent into a clean **flowchart (graph)** made of **4 simple building blocks**:

| Component | Plain-English Meaning | In Lesson 2's Code |
|---|---|---|
| **State (`AgentState`)** | The shared "clipboard" passed between every step | `messages: Annotated[list[AnyMessage], operator.add]` *(appends new messages instead of overwriting!)* |
| **Nodes** | Python functions that do work and return updates to State | `"llm"` (calls the model) and `"action"` (runs tools) |
| **Edges** | Fixed arrows connecting one node to the next | `action → llm` (always send tool results back to the LLM) |
| **Conditional Edges** | A decision diamond (`if/else`) choosing where to go next | `llm → exists_action`: if `tool_calls` exist go to `"action"`, else `END` |

```text
         ┌─────────────────────────────┐
         ▼                             │
START ─► [ llm ] ──(tool_calls?)──► [ action ]
            │
            └──(no tool_calls)──► END
```

### Why `Annotated[list[AnyMessage], operator.add]` Matters
Without `operator.add` (or `add_messages`), returning `{"messages": [new_msg]}` from a node would **overwrite** and erase the entire conversation history. The reducer (`operator.add`) tells LangGraph: *"append this new message to the existing list!"*

---

## 2. What Changed in Modern LangGraph? (Course vs. Current Production)

| Course Notebook (2024) | Modern Production LangGraph (Current) |
|---|---|
| `operator.add` on `AgentState` | **`MessagesState`** (built-in state using `add_messages` reducer) |
| Hand-writing `take_action` & `exists_action` | Built-in **`ToolNode(tools)`** + **`tools_condition`** |
| `graph.set_entry_point("llm")` | **`graph.add_edge(START, "llm")`** |
| `TavilySearchResults` (`langchain_community`) | **`TavilySearch`** (`langchain-tavily`) or custom `@tool` functions |

---

## 3. Our Custom Simple Example: GCP Cloud Assistant With Tools (Vertex AI Gemini)

Instead of only web search, here is a clean modern LangGraph agent using **Vertex AI Gemini** (`ChatVertexAI`) with two custom tools (`estimate_cloud_run_cost` and `get_gcp_role_for_service`):

```python
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain_google_vertexai import ChatVertexAI
# Or OpenAI: from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition

# 1. Define simple tools using @tool
@tool
def get_gcp_role_for_service(service: str) -> str:
    """Return the recommended least-privilege IAM role for a GCP service."""
    roles = {
        "vertex_ai": "roles/aiplatform.user (Vertex AI User)",
        "cloud_storage": "roles/storage.objectViewer (Storage Object Viewer)",
        "bigquery": "roles/bigquery.dataViewer (BigQuery Data Viewer)",
    }
    return roles.get(service.lower(), "Check GCP IAM documentation for exact least-privilege role.")

@tool
def estimate_monthly_tokens_cost(millions_of_tokens: float, price_per_million: float) -> float:
    """Estimate monthly LLM API cost in USD."""
    return round(millions_of_tokens * price_per_million, 2)

tools = [get_gcp_role_for_service, estimate_monthly_tokens_cost]

# 2. Bind tools to Gemini on Vertex AI
model = ChatVertexAI(model="gemini-2.5-flash", temperature=0.0).bind_tools(tools)

# 3. Define the LLM node
def call_model(state: MessagesState):
    response = model.invoke(state["messages"])
    return {"messages": [response]}

# 4. Build the Graph (much cleaner with ToolNode + tools_condition!)
graph = StateGraph(MessagesState)
graph.add_node("llm", call_model)
graph.add_node("tools", ToolNode(tools))

graph.add_edge(START, "llm")
graph.add_conditional_edges("llm", tools_condition)  # Automatically routes to "tools" or END
graph.add_edge("tools", "llm")

agent = graph.compile()

# 5. Run a multi-tool question!
result = agent.invoke({
    "messages": [
        HumanMessage(
            content="Which IAM role do I need for vertex_ai, and what will 12.5 million tokens cost at $0.15 per million?"
        )
    ]
})
print(result["messages"][-1].content)
```

### Sample Execution Flow & Output
```text
Step 1 [START -> llm]
  Gemini sees 2 independent questions and emits 2 parallel tool_calls:
    1) get_gcp_role_for_service(service="vertex_ai")
    2) estimate_monthly_tokens_cost(millions_of_tokens=12.5, price_per_million=0.15)

Step 2 [tools_condition -> tools (ToolNode)]
  Executes both tools and appends 2 ToolMessages to state['messages']:
    1) "roles/aiplatform.user (Vertex AI User)"
    2) "1.88"

Step 3 [tools -> llm]
  Gemini reads both ToolMessages and generates the final answer (no more tool_calls).

Step 4 [tools_condition -> END]
Final Output:
"For Vertex AI, assign the least-privilege role `roles/aiplatform.user` (Vertex AI User).
At $0.15 per million tokens, 12.5 million tokens will cost approximately $1.88 per month."
```

---

## Key Takeaways
- **LangGraph = State + Nodes + Edges + Conditional Edges.**
- The LLM itself **never executes Python functions** — it only outputs structured `tool_calls`, and your **`tools` node** runs them and hands `ToolMessage` results back to the LLM.
- In modern LangGraph, use **`MessagesState` + `ToolNode` + `tools_condition`** to avoid writing repetitive boilerplate.
