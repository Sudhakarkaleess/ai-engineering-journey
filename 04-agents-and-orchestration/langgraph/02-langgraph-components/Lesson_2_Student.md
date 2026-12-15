# Lesson 2 : LangGraph Components


```python
from dotenv import load_dotenv
_ = load_dotenv()
```


```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated
import operator
from langchain_core.messages import AnyMessage, SystemMessage, HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langchain_community.tools.tavily_search import TavilySearchResults
```


```python
tool = TavilySearchResults(max_results=4) #increased number of results
print(type(tool))
print(tool.name)
```

**Sample Execution Output (Assumed):**
```text
<class 'langchain_community.tools.tavily_search.tool.TavilySearchResults'>
tavily_search_results_json
```

> If you are not familiar with python typing annotation, you can refer to the [python documents](https://docs.python.org/3/library/typing.html).


```python
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
```

> Note: in `take_action` below, some logic was added to cover the case that the LLM returned a non-existent tool name. Even with function calling, LLMs can still occasionally hallucinate. Note that all that is done is instructing the LLM to try again! An advantage of an agentic organization.


```python
class Agent:

    def __init__(self, model, tools, system=""):
        self.system = system
        graph = StateGraph(AgentState)
        graph.add_node("llm", self.call_openai)
        graph.add_node("action", self.take_action)
        graph.add_conditional_edges(
            "llm",
            self.exists_action,
            {True: "action", False: END}
        )
        graph.add_edge("action", "llm")
        graph.set_entry_point("llm")
        self.graph = graph.compile()
        self.tools = {t.name: t for t in tools}
        self.model = model.bind_tools(tools)

    def exists_action(self, state: AgentState):
        result = state['messages'][-1]
        return len(result.tool_calls) > 0

    def call_openai(self, state: AgentState):
        messages = state['messages']
        if self.system:
            messages = [SystemMessage(content=self.system)] + messages
        message = self.model.invoke(messages)
        return {'messages': [message]}

    def take_action(self, state: AgentState):
        tool_calls = state['messages'][-1].tool_calls
        results = []
        for t in tool_calls:
            print(f"Calling: {t}")
            if not t['name'] in self.tools:      # check for bad tool name from LLM
                print("\n ....bad tool name....")
                result = "bad tool name, retry"  # instruct LLM to retry if bad
            else:
                result = self.tools[t['name']].invoke(t['args'])
            results.append(ToolMessage(tool_call_id=t['id'], name=t['name'], content=str(result)))
        print("Back to the model!")
        return {'messages': results}
```


```python
prompt = """You are a smart research assistant. Use the search engine to look up information. \
You are allowed to make multiple calls (either together or in sequence). \
Only look up information when you are sure of what you want. \
If you need to look up some information before asking a follow up question, you are allowed to do that!
"""

model = ChatOpenAI(model="gpt-3.5-turbo")  #reduce inference cost
abot = Agent(model, [tool], system=prompt)
```


```python
from IPython.display import Image

Image(abot.graph.get_graph().draw_png())
```

**Sample Output (Rendered Graph Structure):**
```text
      __start__
          │
          ▼
     ┌─────────┐
     │   llm   │◄──────────┐
     └────┬────┘           │
          │ exists_action  │
     ┌────┴────┐           │
   False      True         │
     │         │           │
     ▼         ▼           │
  __end__   ┌────────┐     │
            │ action │─────┘
            └────────┘
```


```python
messages = [HumanMessage(content="What is the weather in sf?")]
result = abot.graph.invoke({"messages": messages})
```

**Sample Execution Output (Case 1 — Single Tool Call):**
```text
Calling: {'name': 'tavily_search_results_json', 'args': {'query': 'current weather in San Francisco'}, 'id': 'call_sf_001'}
Back to the model!
```


```python
result
```

**Sample Execution Output (`result` state dict with all 4 messages):**
```text
{
  'messages': [
    HumanMessage(content='What is the weather in sf?'),
    AIMessage(content='', tool_calls=[{'name': 'tavily_search_results_json', 'args': {'query': 'current weather in San Francisco'}, 'id': 'call_sf_001'}]),
    ToolMessage(content="[{'url': 'https://www.weatherapi.com/', 'content': 'San Francisco: 61°F (16°C), Partly cloudy, Humidity 72%, Wind 11 mph W'}]", name='tavily_search_results_json', tool_call_id='call_sf_001'),
    AIMessage(content='The current weather in San Francisco is 61°F (16°C) and partly cloudy, with 72% humidity and a 11 mph west wind.')
  ]
}
```


```python
result['messages'][-1].content
```

**Sample Execution Output (Case 1 Final Answer):**
```text
'The current weather in San Francisco is 61°F (16°C) and partly cloudy, with 72% humidity and a 11 mph west wind.'
```


```python
messages = [HumanMessage(content="What is the weather in SF and LA?")]
result = abot.graph.invoke({"messages": messages})
```

**Sample Execution Output (Case 2 — Parallel Tool Calls in One Turn):**
```text
Calling: {'name': 'tavily_search_results_json', 'args': {'query': 'current weather in San Francisco'}, 'id': 'call_sf_002'}
Calling: {'name': 'tavily_search_results_json', 'args': {'query': 'current weather in Los Angeles'}, 'id': 'call_la_002'}
Back to the model!
```


```python
result['messages'][-1].content
```

**Sample Execution Output (Case 2 Final Answer):**
```text
'Currently, San Francisco is 61°F (16°C) and partly cloudy, while Los Angeles is warmer at 74°F (23°C) and sunny.'
```


```python
# Note, the query was modified to produce more consistent results. 
# Results may vary per run and over time as search information and models change.

query = "Who won the super bowl in 2024? In what state is the winning team headquarters located? \
What is the GDP of that state? Answer each question." 
messages = [HumanMessage(content=query)]

model = ChatOpenAI(model="gpt-4o")  # requires more advanced model
abot = Agent(model, [tool], system=prompt)
result = abot.graph.invoke({"messages": messages})
```

**Sample Execution Output (Case 3 — Multi-Hop Sequential Agent Loop):**
```text
# Turn 1 (llm -> action): Find 2024 Super Bowl winner
Calling: {'name': 'tavily_search_results_json', 'args': {'query': 'Who won the Super Bowl in 2024'}, 'id': 'call_sb_001'}
Back to the model!

# Turn 2 (llm -> action): Now that it knows "Kansas City Chiefs", look up headquarters state
Calling: {'name': 'tavily_search_results_json', 'args': {'query': 'Kansas City Chiefs headquarters state'}, 'id': 'call_sb_002'}
Back to the model!

# Turn 3 (llm -> action): Now that it knows "Missouri", look up Missouri's GDP
Calling: {'name': 'tavily_search_results_json', 'args': {'query': 'GDP of Missouri'}, 'id': 'call_sb_003'}
Back to the model!
```


```python
print(result['messages'][-1].content)
```

**Sample Execution Output (Case 3 Final Answer):**
```text
1. **2024 Super Bowl Winner:** The Kansas City Chiefs won Super Bowl LVIII in February 2024 (defeating the San Francisco 49ers 25–22 in overtime).
2. **Headquarters State:** The Kansas City Chiefs are headquartered in Kansas City, **Missouri**.
3. **GDP of Missouri:** Missouri's GDP is approximately **$422 billion** (nominal annual GDP).
```
