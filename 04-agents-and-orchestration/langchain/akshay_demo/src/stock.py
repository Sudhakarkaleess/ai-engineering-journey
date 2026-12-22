"""Converted from src/stock.js — fetches real-time stock count for a menu item."""

import json
from pathlib import Path
from urllib.request import urlopen

LOCAL_STOCK_PATH = Path(__file__).resolve().parent.parent / "public" / "stock.json"


def get_stock(item_id: str) -> int | None:
    """Fetch stock for item_id from local HTTP server (port 3000), falling back to public/stock.json."""
    print("Fetching the stock for item:", item_id)
    try:
        with urlopen("http://127.0.0.1:3000/stock.json", timeout=2) as res:
            stock = json.loads(res.read().decode("utf-8"))
    except Exception:
        with open(LOCAL_STOCK_PATH, "r", encoding="utf-8") as f:
            stock = json.load(f)
    return stock.get(item_id)
