# Lesson 1 Demo Re-Implemented in LangGraph (Dogs Weight + Calculator)

[← LangGraph Index](../README.md) | [Lesson 1 (From Scratch)](../01-agent-from-scratch/Lesson_1_Student.md) | [Lesson 2 Notebook](./Lesson_2_Student.md)

---

## What Changed From Lesson 1 → Lesson 2 (LangGraph)?

| Lesson 1 (From Scratch) | Lesson 2 (LangGraph) |
|---|---|
| Long manual `Thought / Action / PAUSE / Observation` system prompt | Native **tool calling** (`@tool` + `model.bind_tools(tools)`) |
| Fragile regex (`^Action: (\w+): (.*)$`) to parse tool calls | Structured `tool_calls` returned directly by the LLM |
| Manual `while i < max_turns:` loop | **`StateGraph`** (`START → llm ⇄ tools → END`) |
| Manual `self.messages.append(...)` list | **`MessagesState`** (auto-appends `HumanMessage`, `AIMessage`, `ToolMessage`) |
| Passing tool results as fake `user` messages (`"Observation: ..."`) | Proper **`ToolMessage`** objects matched by `tool_call_id` |

---

## Full LangGraph Implementation (Same Tools & Questions as Lesson 1)

```python
from dotenv import load_dotenv
_ = load_dotenv()

from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
# Or on GCP Vertex AI (1-line swap!):
# from langchain_google_vertexai import ChatVertexAI
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition


# 1. Define the exact same 2 tools from Lesson 1 using @tool
@tool
def calculate(expression: str) -> str:
    """Runs a math calculation (e.g. '37 + 20' or '4 * 7 / 3') and returns the number."""
    return str(eval(expression))


@tool
def average_dog_weight(breed: str) -> str:
    """Returns the average weight of a dog when given the breed."""
    if breed in "Scottish Terrier":
        return "Scottish Terriers average 20 lbs"
    elif breed in "Border Collie":
        return "a Border Collies average weight is 37 lbs"
    elif breed in "Toy Poodle":
        return "a toy poodles average weight is 7 lbs"
    else:
        return "An average dog weighs 50 lbs"


tools = [calculate, average_dog_weight]

# 2. Bind tools to the LLM (no Thought/Action/PAUSE regex prompt needed!)
model = ChatOpenAI(model="gpt-4o", temperature=0).bind_tools(tools)
# model = ChatVertexAI(model="gemini-2.5-flash", temperature=0).bind_tools(tools)

SYSTEM_PROMPT = "You are a helpful assistant. Use the available tools to look up dog weights and calculate totals accurately."


# 3. Define the LLM node
def call_model(state: MessagesState):
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = model.invoke(messages)
    return {"messages": [response]}


# 4. Build and compile the LangGraph StateGraph
graph = StateGraph(MessagesState)
graph.add_node("llm", call_model)
graph.add_node("tools", ToolNode(tools))

graph.add_edge(START, "llm")
graph.add_conditional_edges("llm", tools_condition)  # tool_calls -> "tools", else -> END
graph.add_edge("tools", "llm")

abot = graph.compile()
```

---

## Case 1: Toy Poodle Weight

```python
res1 = abot.invoke({"messages": [HumanMessage(content="How much does a toy poodle weigh?")]})
print(res1["messages"][-1].content)
```

### Sample Execution Flow & Output
```text
Step 1 [START -> llm]
  AIMessage(tool_calls=[{'name': 'average_dog_weight', 'args': {'breed': 'Toy Poodle'}, 'id': 'call_01'}])

Step 2 [tools_condition -> tools (ToolNode)]
  ToolMessage(name='average_dog_weight', content='a toy poodles average weight is 7 lbs', tool_call_id='call_01')

Step 3 [tools -> llm]
  AIMessage(content='A Toy Poodle weighs an average of 7 lbs.')

Step 4 [tools_condition -> END]
Output:
A Toy Poodle weighs an average of 7 lbs.
```

---

## Case 2: Two Dogs Combined Weight (Border Collie + Scottish Terrier)

```python
question = "I have 2 dogs, a border collie and a scottish terrier. What is their combined weight?"
res2 = abot.invoke({"messages": [HumanMessage(content=question)]})
print(res2["messages"][-1].content)
```

### Sample Execution Flow & Output
Notice a big upgrade over Lesson 1: LangGraph + modern tool calling looks up **both dogs in parallel in Turn 1** (instead of 2 separate turns), then calls `calculate` in Turn 2!

```text
Step 1 [START -> llm]
  AIMessage(tool_calls=[
      {'name': 'average_dog_weight', 'args': {'breed': 'Border Collie'}, 'id': 'call_bc'},
      {'name': 'average_dog_weight', 'args': {'breed': 'Scottish Terrier'}, 'id': 'call_st'},
  ])

Step 2 [tools_condition -> tools (ToolNode)]
  ToolMessage(name='average_dog_weight', content='a Border Collies average weight is 37 lbs', tool_call_id='call_bc')
  ToolMessage(name='average_dog_weight', content='Scottish Terriers average 20 lbs', tool_call_id='call_st')

Step 3 [tools -> llm]
  AIMessage(tool_calls=[
      {'name': 'calculate', 'args': {'expression': '37 + 20'}, 'id': 'call_calc'}
  ])

Step 4 [tools_condition -> tools (ToolNode)]
  ToolMessage(name='calculate', content='57', tool_call_id='call_calc')

Step 5 [tools -> llm]
  AIMessage(content='The combined average weight of a Border Collie (37 lbs) and a Scottish Terrier (20 lbs) is 57 lbs.')

Step 6 [tools_condition -> END]
Output:
The combined average weight of a Border Collie (37 lbs) and a Scottish Terrier (20 lbs) is 57 lbs.
```

### Inspecting `res2["messages"]` (Compare With Lesson 1's `abot.messages`!)
```text
[
  HumanMessage(content='I have 2 dogs, a border collie and a scottish terrier. What is their combined weight?'),
  AIMessage(content='', tool_calls=[average_dog_weight('Border Collie'), average_dog_weight('Scottish Terrier')]),
  ToolMessage(name='average_dog_weight', content='a Border Collies average weight is 37 lbs'),
  ToolMessage(name='average_dog_weight', content='Scottish Terriers average 20 lbs'),
  AIMessage(content='', tool_calls=[calculate('37 + 20')]),
  ToolMessage(name='calculate', content='57'),
  AIMessage(content='The combined average weight of a Border Collie (37 lbs) and a Scottish Terrier (20 lbs) is 57 lbs.')
]
```
