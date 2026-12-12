"""One object that answers every question the app and API ask.

- top_rated(filters)          -> best places for anyone (SQL, Bayesian average)
- recommend(liked, filters)   -> places for *you*, from places you liked (your wishlist)
- top_bites(place)            -> the dishes reviewers praise there
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .ranking import connect, top_rated
from .recommend import EASE, like_matrix

EASE_LAMBDA = 200  # chosen on validation, see reports/offline_eval.json


@dataclass
class Filters:
    cuisine: str | None = None
    max_price: int | None = None  # 1-4 ($ to $$$$)
    min_reviews: int = 10


class TopBites:
    def __init__(self, tables: dict[str, pd.DataFrame], lam: float = EASE_LAMBDA):
        self.restaurants = tables["restaurants"].set_index("item", drop=False).sort_index()
        self.interactions = tables["interactions"]
        self.dishes = tables["dishes"]
        self.n_items = len(self.restaurants)
        X = like_matrix(self.interactions, int(self.interactions["user"].max()) + 1, self.n_items)
        self.model = EASE(lam).fit(X)
        self.n_reviews = np.bincount(self.interactions["item"], minlength=self.n_items)
        self.con = connect(self.restaurants.reset_index(drop=True), self.interactions)

    def cuisines(self) -> list[str]:
        counts = self.restaurants["cuisine"].value_counts()
        return counts[counts >= 5].index.tolist()

    def search(self, text: str, k: int = 10) -> pd.DataFrame:
        hit = self.restaurants["name"].str.contains(text, case=False, regex=False)
        return self.restaurants[hit].head(k)

    def top_rated(self, f: Filters = Filters(), k: int = 20) -> pd.DataFrame:  # noqa: B008
        return top_rated(
            self.con, cuisine=f.cuisine, max_price=f.max_price, min_reviews=f.min_reviews, k=k
        )

    def recommend(
        self,
        liked: list[int],
        f: Filters = Filters(),  # noqa: B008
        k: int = 10,
    ) -> pd.DataFrame:
        x = sp.csr_matrix(
            (np.ones(len(liked)), (np.zeros(len(liked)), liked)), shape=(1, self.n_items)
        )
        scores = self.model.score(x)[0]
        r = self.restaurants
        mask = np.ones(self.n_items, bool)
        mask[liked] = False
        mask &= self.n_reviews >= f.min_reviews
        if f.cuisine:
            mask &= (r["cuisine"] == f.cuisine).to_numpy()
        if f.max_price:
            mask &= (r["price_level"] <= f.max_price).fillna(False).to_numpy()
        scores = np.where(mask, scores, -np.inf)
        top = np.argsort(-scores)[:k]
        top = top[np.isfinite(scores[top])]
        out = r.iloc[top][["item", "name", "cuisine", "price_level", "address"]].copy()
        out["score"] = scores[top].round(4)
        out["because_you_liked"] = [self._because(i, liked) for i in top]
        return out.reset_index(drop=True)

    def top_bites(self, item: int, k: int = 3) -> list[str]:
        gid = self.restaurants.loc[item, "gmap_id"]
        d = self.dishes[self.dishes["gmap_id"] == gid].nlargest(k, "mentions")
        return d["dish"].tolist()

    def _because(self, item: int, liked: list[int]) -> str:
        """The liked place that contributes most to this recommendation."""
        contrib = self.model.B[liked, item]
        return str(self.restaurants.loc[liked[int(np.argmax(contrib))], "name"])
