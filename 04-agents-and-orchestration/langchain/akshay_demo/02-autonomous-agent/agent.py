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
SAMPLE EXECUTION OUTPUTS (ASSUMED)
================================================================================

--- Case 1: Default Question (Single Tool Call) ---
$ python 02-autonomous-agent/agent.py

Fetching menu items...

human What is the price of Paneer Roll?

{'name': 'menuTool', 'args': {}, 'id': 'call_abc123', 'type': 'tool_call'}

tool menuTool [{'id': 'P01', 'name': 'Paneer roll', 'pricePaise': 22000}, {'id': 'V02', 'name': 'Veg wrap', 'pricePaise': 16000}, {'id': 'D03', 'name': 'Masala dosa', 'pricePaise': 8000}]

ai The Paneer Roll at Namaste Eats costs ₹220 (22,000 paise). Let me know if you'd like me to check if it's currently in stock!


--- Case 2: Multi-Step Question (Automatic 2-Hop Loop: menuTool -> stockTool) ---
$ python 02-autonomous-agent/agent.py "Is Paneer Roll available right now and what is its price?"

Fetching menu items...
Fetching the stock for item: P01

human Is Paneer Roll available right now and what is its price?

{'name': 'menuTool', 'args': {}, 'id': 'call_001', 'type': 'tool_call'}

tool menuTool [{'id': 'P01', 'name': 'Paneer roll', 'pricePaise': 22000}, {'id': 'V02', 'name': 'Veg wrap', 'pricePaise': 16000}, {'id': 'D03', 'name': 'Masala dosa', 'pricePaise': 8000}]

{'name': 'stockTool', 'args': {'item_id': 'P01'}, 'id': 'call_002', 'type': 'tool_call'}

tool stockTool 2

ai Yes! Paneer Roll is currently available (we have 2 left in stock) and it costs ₹220. Would you like to check any other items on our menu?


--- Case 3: Item Not on Menu (No Hallucination Guardrail) ---
$ python 02-autonomous-agent/agent.py "Do you serve Chicken Biryani?"

Fetching menu items...

human Do you serve Chicken Biryani?

{'name': 'menuTool', 'args': {}, 'id': 'call_003', 'type': 'tool_call'}

tool menuTool [{'id': 'P01', 'name': 'Paneer roll', 'pricePaise': 22000}, {'id': 'V02', 'name': 'Veg wrap', 'pricePaise': 16000}, {'id': 'D03', 'name': 'Masala dosa', 'pricePaise': 8000}]

ai I checked our menu and we don't currently offer Chicken Biryani at Namaste Eats. Right now we have Paneer Roll (₹220), Veg Wrap (₹160), and Masala Dosa (₹80).
================================================================================
"""

