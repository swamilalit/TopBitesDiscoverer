"""Find the dishes people praise at each place: "top bites".

A fixed dish vocabulary is matched against 4-5 star reviews (whole words, plural-aware).
Simple on purpose: it is transparent, fast over 500k reviews, and wrong in predictable ways
(it can't tell "the fries were cold" from "great fries"; only positive reviews are used to
limit that).
"""

from __future__ import annotations

import re
from collections import Counter

DISHES = [
    # mains
    "burger",
    "cheeseburger",
    "pizza",
    "pasta",
    "lasagna",
    "risotto",
    "steak",
    "ribs",
    "brisket",
    "pulled pork",
    "fried chicken",
    "wings",
    "chicken sandwich",
    "sandwich",
    "tacos",
    "burrito",
    "quesadilla",
    "enchiladas",
    "nachos",
    "sushi",
    "sashimi",
    "ramen",
    "pho",
    "pad thai",
    "curry",
    "biryani",
    "tikka masala",
    "butter chicken",
    "naan",
    "dumplings",
    "bao",
    "fried rice",
    "noodles",
    "dim sum",
    "kebab",
    "falafel",
    "shawarma",
    "gyro",
    "hummus",
    "injera",
    "jollof",
    "salmon",
    "crab cakes",
    "oysters",
    "lobster roll",
    "shrimp and grits",
    "fish and chips",
    "mussels",
    "scallops",
    "lamb",
    "duck",
    "pork belly",
    "meatballs",
    "gnocchi",
    "carbonara",
    "mac and cheese",
    "half smoke",
    "hot dog",
    "poke",
    "bibimbap",
    "bulgogi",
    "korean fried chicken",
    "empanadas",
    "arepas",
    "pupusas",
    "ceviche",
    "paella",
    "tapas",
    "charcuterie",
    "cheese plate",
    # breakfast & brunch
    "pancakes",
    "waffles",
    "french toast",
    "eggs benedict",
    "omelette",
    "bagel",
    "avocado toast",
    "breakfast sandwich",
    "biscuits",
    "chicken and waffles",
    "croissant",
    # sides & starters
    "fries",
    "truffle fries",
    "onion rings",
    "salad",
    "caesar salad",
    "soup",
    "chili",
    "brussels sprouts",
    "calamari",
    "spring rolls",
    "edamame",
    "guacamole",
    # sweets & drinks
    "cheesecake",
    "tiramisu",
    "donut",
    "doughnut",
    "cupcake",
    "cookie",
    "brownie",
    "gelato",
    "ice cream",
    "milkshake",
    "crepe",
    "baklava",
    "churros",
    "pie",
    "cake",
    "latte",
    "cappuccino",
    "espresso",
    "cold brew",
    "matcha",
    "bubble tea",
    "smoothie",
    "margarita",
    "cocktail",
    "mimosa",
]
ALIASES = {"doughnut": "donut", "cheeseburger": "burger"}

_PATTERN = re.compile(
    r"\b("
    + "|".join(sorted((re.escape(d) for d in DISHES), key=len, reverse=True))
    + r")(?:e?s)?\b",
    re.IGNORECASE,
)


def count_dishes(text: str) -> Counter:
    """Count each dish at most once per review (one review = one vote)."""
    found = {m.group(1).lower() for m in _PATTERN.finditer(text)}
    return Counter(ALIASES.get(d, d) for d in found)
