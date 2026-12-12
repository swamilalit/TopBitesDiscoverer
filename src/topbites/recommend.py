"""Personalised recommendations and their offline evaluation.

    python -m topbites.recommend          # writes reports/offline_eval.{json,md}

Signal: a review of 4-5 stars counts as "liked" (a 1-star visit is not a vote for more of
the same). Protocol: for every user, their most recent liked place is the test item and the
one before it the validation item; everything earlier is training. Hyperparameters are
chosen on validation, results reported on test. Places the user already reviewed are never
recommended back.

Models: popularity, Bayesian top-rated, item-kNN (cosine), and EASE (Steck, WWW 2019): a
linear item-item model with a closed-form solution, B = I - P / diag(P), P = (X'X + λI)^-1.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .ranking import bayes_scores

ROOT = Path(__file__).resolve().parents[2]
LIKE = 4
K = 10


@dataclass
class Split:
    train: pd.DataFrame  # all reviews before the validation item (any rating)
    val: pd.DataFrame  # one liked item per user
    test: pd.DataFrame  # one liked item per user (latest)
    n_users: int
    n_items: int


def leave_last_out(inter: pd.DataFrame, n_items: int, min_train_likes: int = 3) -> Split:
    inter = inter.sort_values(["user", "time_ms"])
    liked = inter[inter["rating"] >= LIKE]
    rank = liked.groupby("user").cumcount(ascending=False)  # 0 = latest like
    test, val = liked[rank == 0], liked[rank == 1]
    cut = val.set_index("user")["time_ms"]
    train = inter[inter["time_ms"] < inter["user"].map(cut).fillna(-1)]
    likes_in_train = train[train["rating"] >= LIKE].groupby("user").size()
    keep = likes_in_train[likes_in_train >= min_train_likes].index
    return Split(
        train[train["user"].isin(keep)],
        val[val["user"].isin(keep)],
        test[test["user"].isin(keep)],
        int(inter["user"].max()) + 1,
        n_items,
    )


def like_matrix(train: pd.DataFrame, n_users: int, n_items: int) -> sp.csr_matrix:
    liked = train[train["rating"] >= LIKE]
    return sp.csr_matrix(
        (np.ones(len(liked), dtype=np.float32), (liked["user"], liked["item"])),
        shape=(n_users, n_items),
    )


class Popularity:
    def fit(self, X: sp.csr_matrix, train: pd.DataFrame) -> Popularity:
        self.scores = np.asarray(X.sum(axis=0)).ravel()
        return self

    def score(self, X_users: sp.csr_matrix) -> np.ndarray:
        return np.tile(self.scores, (X_users.shape[0], 1))


class TopRated(Popularity):
    def fit(self, X: sp.csr_matrix, train: pd.DataFrame) -> TopRated:
        self.scores = bayes_scores(train, X.shape[1])
        return self


class ItemKNN:
    def __init__(self, k: int = 100):
        self.k = k

    def fit(self, X: sp.csr_matrix, train: pd.DataFrame | None = None) -> ItemKNN:
        norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=0)).ravel()) + 1e-9
        S = (X.T @ X).toarray() / np.outer(norms, norms)
        np.fill_diagonal(S, 0)
        if self.k < S.shape[0]:  # keep the k nearest neighbours of each item
            drop = np.argpartition(-S, self.k, axis=1)[:, self.k :]
            np.put_along_axis(S, drop, 0, axis=1)
        self.S = S.astype(np.float32)
        return self

    def score(self, X_users: sp.csr_matrix) -> np.ndarray:
        return np.asarray(X_users @ self.S.T)


class EASE:
    def __init__(self, lam: float = 200.0):
        self.lam = lam

    def fit(self, X: sp.csr_matrix, train: pd.DataFrame | None = None) -> EASE:
        G = (X.T @ X).toarray().astype(np.float64)
        G[np.diag_indices_from(G)] += self.lam
        P = np.linalg.inv(G)
        B = -P / np.diag(P)
        np.fill_diagonal(B, 0)
        self.B = B.astype(np.float32)
        return self

    def score(self, X_users: sp.csr_matrix) -> np.ndarray:
        return np.asarray(X_users @ self.B)


def evaluate(
    model,
    X: sp.csr_matrix,
    seen: sp.csr_matrix,
    target: pd.DataFrame,
    k: int = K,
    batch: int = 2048,
) -> dict[str, float]:
    users, items = target["user"].to_numpy(), target["item"].to_numpy()
    hits, ndcg = np.zeros(len(users)), np.zeros(len(users))
    for start in range(0, len(users), batch):
        u = users[start : start + batch]
        scores = model.score(X[u])
        scores[seen[u].nonzero()] = -np.inf  # never recommend a place they've reviewed
        target_score = scores[np.arange(len(u)), items[start : start + batch]]
        rank = (scores > target_score[:, None]).sum(axis=1)
        hit = rank < k
        hits[start : start + batch] = hit
        ndcg[start : start + batch] = np.where(hit, 1 / np.log2(rank + 2), 0)
    return {f"hr@{k}": round(float(hits.mean()), 4), f"ndcg@{k}": round(float(ndcg.mean()), 4)}


def main() -> None:
    from .data import load

    tables = load()
    n_items = len(tables["restaurants"])
    s = leave_last_out(tables["interactions"], n_items)
    X = like_matrix(s.train, s.n_users, n_items)
    seen = sp.csr_matrix((np.ones(len(s.train)), (s.train["user"], s.train["item"])), shape=X.shape)
    # Validation: train on everything before val. Test: add the val item to history.
    grid = {
        "Item-kNN": [("k", v, ItemKNN(v)) for v in (50, 100, 200, 400, 800, 1600)],
        "EASE": [("lambda", v, EASE(v)) for v in (50, 100, 200, 500, 1000, 2000)],
    }
    tuned = {}
    for name, options in grid.items():
        results = [(evaluate(m.fit(X), X, seen, s.val)["ndcg@10"], p, v, m) for p, v, m in options]
        best = max(results, key=lambda r: r[0])
        tuned[name] = {
            "param": best[1],
            "value": best[2],
            "val_ndcg@10": best[0],
            "grid": {str(v): sc for sc, _, v, _ in results},
        }

    full = pd.concat([s.train, s.val])
    X_test = like_matrix(full, s.n_users, n_items)
    seen_test = sp.csr_matrix((np.ones(len(full)), (full["user"], full["item"])), shape=X.shape)
    models = {
        "Popularity": Popularity(),
        "Top-rated (Bayesian)": TopRated(),
        "Item-kNN": ItemKNN(tuned["Item-kNN"]["value"]),
        "EASE": EASE(tuned["EASE"]["value"]),
    }
    results = {}
    for name, m in models.items():
        m.fit(X_test, full)
        results[name] = evaluate(m, X_test, seen_test, s.test) | evaluate(
            m, X_test, seen_test, s.test, k=20
        )

    report = {
        "n_users_evaluated": len(s.test),
        "n_items": n_items,
        "n_train_likes": int(X.nnz),
        "tuning": tuned,
        "test": results,
    }
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / "offline_eval.json").write_text(json.dumps(report, indent=2))
    lines = [
        f"# Offline evaluation\n\nLeave-last-out on {len(s.test):,} users, "
        f"{n_items:,} places. Hyperparameters chosen on validation.\n",
        "| Model | HR@10 | NDCG@10 | HR@20 | NDCG@20 |",
        "|---|---|---|---|---|",
    ]
    for name, r in results.items():
        lines.append(
            f"| {name} | {r['hr@10']:.4f} | {r['ndcg@10']:.4f} | {r['hr@20']:.4f} | "
            f"{r['ndcg@20']:.4f} |"
        )
    (out / "offline_eval.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
