"""FastAPI service.

    uvicorn topbites.api:app --port 8000
    curl 'localhost:8000/top-rated?cuisine=Ethiopian&max_price=2'
    curl -X POST localhost:8000/recommend -H 'content-type: application/json' \
         -d '{"liked": [12, 845, 1302], "max_price": 2}'
"""

from __future__ import annotations

from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from .data import load
from .service import Filters, TopBites

app = FastAPI(title="TopBitesDiscoverer", version="1.0.0")


@lru_cache(maxsize=1)
def get_service() -> TopBites:
    return TopBites(load())


class RecommendRequest(BaseModel):
    liked: list[int] = Field(min_length=1, max_length=50, description="item ids you liked")
    cuisine: str | None = None
    max_price: int | None = Field(default=None, ge=1, le=4)
    k: int = Field(default=10, ge=1, le=50)


def _records(df, svc: TopBites) -> list[dict]:
    rows = df.astype(object).where(df.notna(), None).to_dict("records")
    for row in rows:
        row["top_bites"] = svc.top_bites(int(row["item"]))
    return rows


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/top-rated")
def top_rated(
    cuisine: str | None = None,
    max_price: int | None = Query(None, ge=1, le=4),
    k: int = Query(20, ge=1, le=100),
    svc: TopBites = Depends(get_service),
):
    return _records(svc.top_rated(Filters(cuisine, max_price), k), svc)


@app.post("/recommend")
def recommend(req: RecommendRequest, svc: TopBites = Depends(get_service)):
    if max(req.liked) >= svc.n_items or min(req.liked) < 0:
        raise HTTPException(422, f"item ids must be in [0, {svc.n_items - 1}]")
    return _records(svc.recommend(req.liked, Filters(req.cuisine, req.max_price), req.k), svc)
