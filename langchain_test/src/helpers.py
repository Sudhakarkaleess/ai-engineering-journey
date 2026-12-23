import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen

BASE_URL = "https://dummyjson.com/recipes"
HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Accept": "application/json",
}


def _fetch_json(url: str) -> dict:
    req = Request(url, headers=HEADERS)
    with urlopen(req, timeout=5) as res:
        return json.loads(res.read().decode("utf-8"))


def get_menu() -> list[dict]:
    """Fetch all recipe items from DummyJSON."""
    print("Fetching menu items...")
    data = _fetch_json(BASE_URL)
    return data["recipes"]


def get_stock(item_id: str) -> int | None:
    """Fetch stock (servings) for a single recipe by item_id from DummyJSON."""
    print("Fetching stock for item:", item_id)
    try:
        recipe = _fetch_json(f"{BASE_URL}/{item_id}")
        return recipe.get("servings")
    except HTTPError as e:
        if e.code == 404:
            return None
        raise


# if __name__ == "__main__":
#     menu = get_menu()
#     print(f"Total recipes: {len(menu)}")
#     print("First recipe:", menu[0]["id"], "-", menu[0]["name"])

#     stock = get_stock(str(menu[0]["id"]))
#     print("Stock (servings):", stock)

#     missing = get_stock("1")
#     print("Missing item (expected None):", missing)