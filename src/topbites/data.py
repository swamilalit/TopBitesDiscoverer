"""Build the restaurant and interaction tables from Google Local reviews (UCSD, 2021).

    python -m topbites.data --region District_of_Columbia

Privacy: reviewer names are dropped on read, Google user ids are replaced by integers, and
review text is used only to count dish mentions, never stored. Raw files stay in data/raw
(git-ignored).

Outputs in data/:
  restaurants.parquet   one row per food place: name, cuisine, price level, location, rating
  interactions.parquet  user, item, rating, timestamp (one row per review)
  dishes.parquet        dish mention counts per place from 4-5 star reviews
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import urllib.request
from collections import Counter
from pathlib import Path

import pandas as pd

from .dishes import count_dishes

BASE = "https://mcauleylab.ucsd.edu/public_datasets/gdrive/googlelocal"
# Working directory (repo root in development, /app in Docker); override with TOPBITES_HOME.
ROOT = Path(os.environ.get("TOPBITES_HOME", Path.cwd()))
DATA = ROOT / "data"

FOOD = re.compile(
    r"restaurant|cafe|café|coffee|bakery|deli\b|bar\b|grill|pizza|sandwich|fast food|diner|"
    r"bistro|brunch|breakfast|dessert|ice cream|juice|tea house|noodle|sushi|taco|steak|"
    r"barbecue|bbq|eatery|food court|creperie|bagel|donut",
    re.IGNORECASE,
)
NOT_FOOD = re.compile(r"food bank|pet |grocery|liquor|caterer only", re.IGNORECASE)
PRICE = {"$": 1, "$$": 2, "$$$": 3, "$$$$": 4}


def download(region: str) -> dict[str, Path]:
    raw = DATA / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    files = {"meta": f"meta-{region}.json.gz", "reviews": f"review-{region}_10.json.gz"}
    paths = {}
    for kind, name in files.items():
        path = raw / name
        if not path.exists():
            urllib.request.urlretrieve(f"{BASE}/{name}", path)
        paths[kind] = path
    return paths


def is_food(categories: list[str] | None) -> bool:
    cats = " | ".join(categories or [])
    return bool(FOOD.search(cats)) and not NOT_FOOD.search(cats)


def cuisine(categories: list[str]) -> str:
    """'Italian restaurant' -> 'Italian'; fall back to the first category."""
    for c in categories:
        m = re.match(r"(.+?) restaurant$", c)
        if m and m.group(1) not in {"Takeout", "Delivery", "Fast food", "Family", "Fine dining"}:
            return m.group(1)
    return categories[0] if categories else "Other"


def read_jsonl(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def build(region: str) -> dict[str, pd.DataFrame]:
    paths = download(region)
    places = []
    for d in read_jsonl(paths["meta"]):
        if not is_food(d.get("category")):
            continue
        places.append(
            {
                "gmap_id": d["gmap_id"],
                "name": d["name"],
                "cuisine": cuisine(d["category"]),
                "categories": ", ".join(d["category"]),
                "price_level": PRICE.get(d.get("price")),
                "latitude": d.get("latitude"),
                "longitude": d.get("longitude"),
                "address": d.get("address"),
                "google_avg_rating": d.get("avg_rating"),
            }
        )
    restaurants = pd.DataFrame(places).drop_duplicates("gmap_id")
    keep = set(restaurants["gmap_id"])

    rows, dish_counts = [], {}
    for r in read_jsonl(paths["reviews"]):
        gid = r["gmap_id"]
        if gid not in keep or r.get("rating") is None:
            continue
        rows.append((r["user_id"], gid, int(r["rating"]), int(r["time"])))  # name dropped
        if r["rating"] >= 4 and r.get("text"):
            dish_counts.setdefault(gid, Counter()).update(count_dishes(r["text"]))
    inter = pd.DataFrame(rows, columns=["user", "gmap_id", "rating", "time_ms"])
    inter = inter.drop_duplicates(["user", "gmap_id"], keep="last")

    restaurants = restaurants[restaurants["gmap_id"].isin(inter["gmap_id"])].reset_index(drop=True)
    restaurants["item"] = range(len(restaurants))
    users = {u: i for i, u in enumerate(inter["user"].unique())}
    inter = inter.assign(
        user=inter["user"].map(users),
        item=inter["gmap_id"].map(
            dict(zip(restaurants["gmap_id"], restaurants["item"], strict=True))
        ),
    ).drop(columns="gmap_id")
    dishes = pd.DataFrame(
        [(gid, dish, n) for gid, c in dish_counts.items() for dish, n in c.items()],
        columns=["gmap_id", "dish", "mentions"],
    )
    return {"restaurants": restaurants, "interactions": inter, "dishes": dishes}


def load() -> dict[str, pd.DataFrame]:
    return {
        k: pd.read_parquet(DATA / f"{k}.parquet") for k in ("restaurants", "interactions", "dishes")
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", default="District_of_Columbia")
    args = ap.parse_args()
    tables = build(args.region)
    for name, df in tables.items():
        df.to_parquet(DATA / f"{name}.parquet", index=False)
        print(f"{name}: {len(df):,} rows")


if __name__ == "__main__":
    main()
