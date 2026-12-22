"""Converted from langchain/chat.js — manual single-turn tool-calling flow."""

import sys
from model import model_with_tools
from run_tool import run_tool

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


def main() -> None:
    question = sys.argv[1] if len(sys.argv) > 1 else "What is the price of Paneer Roll?"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    response = model_with_tools.invoke(messages)
    calls = response.tool_calls

    if not calls:
        print("No Tools Required...")
        print("\nLLM Response:", response.content)
    else:
        print("\nTools required:", calls)
        tool_result = run_tool(calls[0])

        final_response = model_with_tools.invoke([
            *messages,
            response,
            tool_result,
        ])
        print("LLM Final Response:", final_response.content)


if __name__ == "__main__":
    main()
