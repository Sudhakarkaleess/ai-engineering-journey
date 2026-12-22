"""Converted from src/menu.js — fetches Namaste Eats menu data."""

import json
from pathlib import Path
from urllib.request import urlopen

LOCAL_MENU_PATH = Path(__file__).resolve().parent.parent / "public" / "menu.json"


def get_menu() -> list[dict]:
    """Fetch menu from local HTTP server (port 3000), falling back to public/menu.json."""
    print("Fetching menu items...")
    try:
        with urlopen("http://127.0.0.1:3000/menu.json", timeout=2) as res:
            return json.loads(res.read().decode("utf-8"))
    except Exception:
        with open(LOCAL_MENU_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
