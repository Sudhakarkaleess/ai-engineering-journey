"""Converted from langchain/tools.js — LangChain tools for Namaste Eats Restaurant."""

import sys
from pathlib import Path
from pydantic import BaseModel, Field
from langchain_core.tools import tool

# Ensure akshay_demo/ root is on sys.path so `src` imports cleanly
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.menu import get_menu
from src.stock import get_stock


class StockInput(BaseModel):
    item_id: str = Field(description="The menu item ID (e.g., 'P01', 'V02', 'D03').")


@tool("menuTool")
def menu_tool() -> list[dict]:
    """This is a tool to get information about the full menu of Namaste Eats Restaurant."""
    return get_menu()


@tool("stockTool", args_schema=StockInput)
def stock_tool(item_id: str) -> int | None:
    """This is a tool to fetch the stock availability of the item with item_id."""
    return get_stock(item_id)
