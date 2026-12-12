import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from topbites import api
from topbites.data import cuisine, is_food
from topbites.dishes import count_dishes
from topbites.ranking import bayes_scores, connect, top_rated
from topbites.recommend import EASE, ItemKNN, Popularity, evaluate, leave_last_out, like_matrix
from topbites.service import Filters, TopBites


def tables(seed: int = 0) -> dict[str, pd.DataFrame]:
    """Two taste clusters: users 0-59 like items 0-4, users 60-119 like items 5-9."""
    rng = np.random.default_rng(seed)
    rows, t = [], 0
    for u in range(120):
        items = rng.permutation(range(5) if u < 60 else range(5, 10))[:4]
        for i in items:
            rows.append((u, int(i), int(rng.choice([4, 5])), t))
            t += 1
        rows.append((u, 10, 1, t))  # everyone dislikes item 10
        t += 1
    inter = pd.DataFrame(rows, columns=["user", "item", "rating", "time_ms"])
    restaurants = pd.DataFrame(
        {
            "item": range(11),
            "gmap_id": [f"g{i}" for i in range(11)],
            "name": [f"Place {i}" for i in range(11)],
            "cuisine": ["Thai"] * 5 + ["Italian"] * 5 + ["Thai"],
            "price_level": [1, 2, 3, 4, None, 1, 2, 3, 4, None, 1],
            "latitude": 38.9,
            "longitude": -77.0,
            "address": "DC",
        }
    )
    dishes = pd.DataFrame(
        {"gmap_id": ["g0", "g0", "g1"], "dish": ["pad thai", "curry", "pho"], "mentions": [9, 4, 2]}
    )
    return {"restaurants": restaurants, "interactions": inter, "dishes": dishes}


def test_food_filter_and_cuisine():
    assert is_food(["Thai restaurant"]) and is_food(["Coffee shop"])
    assert not is_food(["Food bank"]) and not is_food(["Hair salon"]) and not is_food(None)
    assert cuisine(["Takeout Restaurant", "Ethiopian restaurant"]) == "Ethiopian"


def test_dish_counting_one_vote_per_review():
    c = count_dishes("Best TACOS ever, tacos again tomorrow. Doughnuts and a cheeseburger!")
    assert c == {"tacos": 1, "donut": 1, "burger": 1}


def test_sql_matches_vectorised_bayes():
    t = tables()
    con = connect(t["restaurants"], t["interactions"])
    sql = top_rated(con, min_reviews=1, k=11).set_index("item")["bayes_rating"]
    vec = bayes_scores(t["interactions"], 11)
    assert np.allclose(sql.sort_index().to_numpy(), vec[sql.sort_index().index], atol=1e-3)
    assert top_rated(con, min_reviews=1, k=11).iloc[-1]["item"] == 10  # disliked place last
    filtered = top_rated(con, cuisine="Italian", max_price=2, min_reviews=1)
    assert set(filtered["item"]) <= {5, 6}


def test_leave_last_out_has_no_future_leakage():
    t = tables()
    s = leave_last_out(t["interactions"], 11, min_train_likes=1)
    last_train = s.train.groupby("user")["time_ms"].max()
    assert (last_train < s.val.set_index("user")["time_ms"].reindex(last_train.index)).all()
    assert (s.val.set_index("user")["time_ms"] < s.test.set_index("user")["time_ms"]).all()


def test_ease_and_knn_learn_taste_clusters():
    t = tables()
    s = leave_last_out(t["interactions"], 11, min_train_likes=1)
    X = like_matrix(s.train, s.n_users, 11)
    seen = like_matrix(s.train.assign(rating=5), s.n_users, 11)
    pop = evaluate(Popularity().fit(X, s.train), X, seen, s.val, k=2)["hr@2"]
    for model in (EASE(1.0), ItemKNN(5)):
        assert evaluate(model.fit(X), X, seen, s.val, k=2)["hr@2"] > pop


def test_service_respects_filters_and_explains():
    svc = TopBites(tables(), lam=1.0)
    recs = svc.recommend([0, 1], Filters(min_reviews=1), k=5)
    assert set(recs["item"][:3]) == {2, 3, 4}  # rest of the liked cluster first
    assert not {0, 1} & set(recs["item"])
    assert recs["because_you_liked"].isin(["Place 0", "Place 1"]).all()
    cheap = svc.recommend([0, 1], Filters(max_price=2, min_reviews=1), k=5)
    assert (cheap["price_level"] <= 2).all()
    assert svc.top_bites(0) == ["pad thai", "curry"]


@pytest.fixture
def client():
    api.app.dependency_overrides[api.get_service] = lambda: TopBites(tables(), lam=1.0)
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()


def test_api(client):
    assert client.get("/health").json() == {"status": "ok"}
    top = client.get("/top-rated", params={"cuisine": "Thai", "k": 3}).json()
    assert len(top) <= 3 and all(r["cuisine"] == "Thai" for r in top)
    recs = client.post("/recommend", json={"liked": [5, 6], "k": 3}).json()
    assert recs and all("top_bites" in r for r in recs)
    assert client.post("/recommend", json={"liked": [99]}).status_code == 422
    assert client.post("/recommend", json={"liked": []}).status_code == 422
