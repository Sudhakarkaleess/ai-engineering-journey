"""Approach 2 (Autonomous Agent) — full multi-step agent loop using create_agent."""

import sys
from dotenv import load_dotenv
from langchain.agents import create_agent
from tools import menu_tool, stock_tool

load_dotenv()

SYSTEM_PROMPT = """You are a helpful and friendly AI assistant for Namaste Eats Restaurant. Your role is to answer customer questions related to the restaurant's menu and the availability of menu items.

You have access to the following tools:

Menu Function: Retrieves menu data, including the dishes offered by the restaurant and their relevant details.
Get Stock Function: Retrieves current inventory and stock availability for menu items.
Instructions
Whenever a customer asks a question about the restaurant's menu, use the Menu Function to retrieve the relevant information.
Reuse previously retrieved menu data whenever possible, rather than making unnecessary repeated tool calls.
Whenever a customer asks about the availability or stock status of a menu item, use the Get Stock Function to verify its current availability.
Use the information returned by these functions as the source of truth when answering customer questions.
Never make up, assume, or hallucinate menu items, dish descriptions, prices, or stock availability. Only provide information supported by the data returned by the tools.
Remember that an item being listed on the menu does not necessarily mean it is currently available. Always verify its stock status using the Get Stock Function when answering availability-related questions.
If the requested menu information or stock status is missing or unavailable in the tool responses, politely inform the customer that you cannot confirm the information. Never guess.
Maintain a friendly, natural, and conversational tone while providing clear and accurate answers.

Your primary objective is to provide customers with accurate information about Namaste Eats' menu and real-time item availability. Always prioritize the data returned by the available tools over your own assumptions or general knowledge. Do NOT MAKE TOOL CALLS UNNECESSARILY, to minimize as much tool calls as possible."""

agent = create_agent(
    model="openai:gpt-4.1-mini",
    # Or swap to GCP Vertex AI Gemini:
    # model="google_vertexai:gemini-2.5-flash",
    tools=[menu_tool, stock_tool],
    system_prompt=SYSTEM_PROMPT,
)


def main() -> None:
    question = sys.argv[1] if len(sys.argv) > 1 else "What is the price of Paneer Roll?"

    result = agent.invoke(
        {"messages": [{"role": "user", "content": question}]},
        config={"recursion_limit": 20},
    )

    for message in result["messages"]:
        msg_type = message.type
        print()

        if getattr(message, "tool_calls", None):
            print(message.tool_calls[0])
        elif msg_type == "tool":
            print(msg_type, message.name, message.content)
        else:
            print(msg_type, message.content)


if __name__ == "__main__":
    main()


"""
================================================================================
HOW THE RESPONSE IS GENERATED & SAMPLE OUTPUTS (ASSUMED)
================================================================================

Question: "Is Paneer Roll available right now and what is its price?"

--- Why "Fetching menu items..." & "Fetching the stock for item: P01" appear ---
Those lines come from `src/menu.py` (`print("Fetching menu items...")`) and
`src/stock.py` (`print("Fetching the stock for item:", item_id)`).
They execute *while* `agent.invoke(...)` is running its internal tool loop,
BEFORE the `for message in result["messages"]:` loop prints anything:

  1. `agent.invoke(...)` sends SystemPrompt + HumanMessage to the LLM.
  2. LLM decides it needs the menu -> returns AIMessage(tool_calls=[menuTool]).
  3. `create_agent` runs `menu_tool()` -> calls `src/menu.py:get_menu()`
     -> prints: "Fetching menu items..." -> appends ToolMessage(menu JSON).
  4. `create_agent` sends updated messages back to the LLM.
  5. LLM sees Paneer Roll has id="P01" -> returns AIMessage(tool_calls=[stockTool(item_id="P01")]).
  6. `create_agent` runs `stock_tool("P01")` -> calls `src/stock.py:get_stock("P01")`
     -> prints: "Fetching the stock for item: P01" -> appends ToolMessage("2").
  7. `create_agent` sends updated messages back to the LLM.
  8. LLM has both price (22000 paise = ₹220) and stock (2) -> returns final AIMessage.
  9. `agent.invoke(...)` finishes and returns `result` dict.


--- 1. What `result` looks like ---
{
  'messages': [
    HumanMessage(content='Is Paneer Roll available right now and what is its price?', id='msg_1'),
    AIMessage(content='', tool_calls=[{'name': 'menuTool', 'args': {}, 'id': 'call_001', 'type': 'tool_call'}], id='msg_2'),
    ToolMessage(content='[{"id": "P01", "name": "Paneer roll", "pricePaise": 22000}, {"id": "V02", "name": "Veg wrap", "pricePaise": 16000}, {"id": "D03", "name": "Masala dosa", "pricePaise": 8000}]', name='menuTool', tool_call_id='call_001', id='msg_3'),
    AIMessage(content='', tool_calls=[{'name': 'stockTool', 'args': {'item_id': 'P01'}, 'id': 'call_002', 'type': 'tool_call'}], id='msg_4'),
    ToolMessage(content='2', name='stockTool', tool_call_id='call_002', id='msg_5'),
    AIMessage(content='Yes! Paneer Roll is currently available (we have 2 left in stock) and it costs ₹220.', id='msg_6')
  ]
}


--- 2. What `result["messages"]` looks like (6 Message objects in order) ---
[
  0: HumanMessage  -> user's original question
  1: AIMessage     -> empty content, tool_calls=[menuTool()]
  2: ToolMessage   -> menuTool output (full JSON menu list)
  3: AIMessage     -> empty content, tool_calls=[stockTool(item_id='P01')]
  4: ToolMessage   -> stockTool output ('2')
  5: AIMessage     -> final customer-facing answer (no tool_calls)
]


--- 3. What the `for message in result["messages"]:` loop actually prints ---
Fetching menu items...
Fetching the stock for item: P01

human Is Paneer Roll available right now and what is its price?

{'name': 'menuTool', 'args': {}, 'id': 'call_001', 'type': 'tool_call'}

tool menuTool [{"id": "P01", "name": "Paneer roll", "pricePaise": 22000}, {"id": "V02", "name": "Veg wrap", "pricePaise": 16000}, {"id": "D03", "name": "Masala dosa", "pricePaise": 8000}]

{'name': 'stockTool', 'args': {'item_id': 'P01'}, 'id': 'call_002', 'type': 'tool_call'}

tool stockTool 2

ai Yes! Paneer Roll is currently available (we have 2 left in stock) and it costs ₹220.
================================================================================
"""

