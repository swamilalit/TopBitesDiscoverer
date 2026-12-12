"""Non-personalised ranking for someone with no history: Bayesian top-rated, with filters.

The SQL in sql/top_rated.sql (inside the package) is the source of truth; `top_rated` runs it
on an in-memory
SQLite copy of the tables, which is also how it would run against PostgreSQL in production.
`bayes_scores` is the vectorised version the recommender evaluation uses.
"""

from __future__ import annotations

import sqlite3
from importlib import resources

import numpy as np
import pandas as pd

SQL = resources.files("topbites").joinpath("sql/top_rated.sql").read_text("utf-8")
PRIOR_WEIGHT = 20  # roughly the median number of reviews per place in a 10-core city slice


def bayes_scores(
    interactions: pd.DataFrame, n_items: int, prior_weight: float = PRIOR_WEIGHT
) -> np.ndarray:
    mu = interactions["rating"].mean()
    g = interactions.groupby("item")["rating"].agg(["count", "sum"])
    scores = np.full(n_items, mu)
    scores[g.index] = (prior_weight * mu + g["sum"]) / (prior_weight + g["count"])
    return scores


def connect(restaurants: pd.DataFrame, interactions: pd.DataFrame) -> sqlite3.Connection:
    con = sqlite3.connect(":memory:", check_same_thread=False)
    restaurants[["item", "name", "cuisine", "price_level"]].to_sql("restaurants", con, index=False)
    interactions[["user", "item", "rating"]].to_sql("interactions", con, index=False)
    con.execute("CREATE INDEX ix_inter_item ON interactions(item)")
    return con


def top_rated(
    con: sqlite3.Connection,
    *,
    cuisine: str | None = None,
    max_price: int | None = None,
    min_reviews: int = 10,
    k: int = 20,
    prior_weight: float = PRIOR_WEIGHT,
) -> pd.DataFrame:
    params = {
        "cuisine": cuisine,
        "max_price": max_price,
        "min_reviews": min_reviews,
        "k": k,
        "prior_weight": prior_weight,
    }
    return pd.read_sql_query(SQL, con, params=params)
