"""Approach 1 (Manual Tool Calling) — manual tool dispatcher."""

from langchain_core.messages import ToolMessage
from tools import menu_tool, stock_tool


def run_tool(call: dict) -> ToolMessage:
    """Execute the requested tool call and return a ToolMessage."""
    if call["name"] == "menuTool":
        return menu_tool.invoke(call)
    elif call["name"] == "stockTool":
        return stock_tool.invoke(call)
    else:
        raise ValueError(f"Tool does not exist: {call['name']}")
