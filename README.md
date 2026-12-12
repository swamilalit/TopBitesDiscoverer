# TopBitesDiscoverer

**Where to eat, and what to order there.** A food recommender built on 333,236 Google reviews of 2,753 places in Washington DC: a Bayesian "best overall" ranking written in SQL, personalised picks from your wishlist (EASE), and the dishes reviewers praise at each place. Served as a FastAPI service and a Streamlit app in one Docker image.

[![CI](https://github.com/swamilalit/TopBitesDiscoverer/actions/workflows/ci.yml/badge.svg)](https://github.com/swamilalit/TopBitesDiscoverer/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

## The problem

Star ratings answer the wrong question. A place with three 5-star reviews outranks one with 4.7 from 2,000 people, and "highest rated" isn't the same as "somewhere *I'd* like". Diners actually ask three things:

1. **What's reliably good here, in my budget?** → Bayesian-average ranking with cuisine and price filters
2. **I liked these places; where next?** → personalised recommendations from a wishlist
3. **What should I order?** → the dishes most praised in 4–5★ reviews

## Results

Offline evaluation, leave-last-out: each user's most recent liked place (4–5★) is hidden, and the model sees everything before it. 20,002 users, 2,753 candidate places, places already visited excluded. Hyperparameters chosen on a separate validation item ([`reports/offline_eval.md`](reports/offline_eval.md)).

| Model | HR@10 | NDCG@10 | HR@20 |
|---|---|---|---|
| Random (expected) | 0.36% | – | 0.73% |
| Top-rated (Bayesian) | 0.89% | 0.003 | 1.61% |
| Popularity | 3.76% | 0.019 | 6.09% |
| Item-kNN (cosine, k=1600) | 8.73% | 0.046 | **13.54%** |
| **EASE (λ=200)** | **8.86%** | **0.046** | 13.49% |

- Personalised models find the place a person actually liked next **2.4× as often as popularity** and ~24× as often as random.
- **The highest-rated places are a poor guess for where someone goes next** (worse than popularity). Ratings measure quality and history measures taste, so the app keeps them as two separate views instead of blending them.
- EASE and item-kNN are effectively tied. EASE is served because it has one hyperparameter and scores a whole wishlist with one matrix multiply (≈30 MB model for 2,753 places).

### Example

Wishlist: *Ben's Chili Bowl* → recommendations, with what to order (real output):

| Place | Cuisine | Price | Order this |
|---|---|---|---|
| Founding Farmers DC | American | $$ | chicken and waffles, cocktail, burger |
| Old Ebbitt Grill | American | $$ | oysters, crab cakes, cocktail |
| Shake Shack | Hamburger | $$ | burger, fries, milkshake |
| Alero Restaurant | Mexican | $$ | margarita, quesadilla, steak |

Ben's Chili Bowl's own top bites come out as *chili, half smoke, fries*, which matches what it's known for.

## Architecture

```mermaid
flowchart LR
    R[(Google Local reviews<br/>DC, 10-core)] --> B[Build tables<br/>food places only<br/>names dropped, ids re-indexed]
    B --> T1[(restaurants)] & T2[(interactions)] & T3[(dish mentions)]
    T1 & T2 --> SQL[top_rated.sql<br/>Bayesian average + filters]
    T2 --> E[EASE<br/>closed-form item-item model]
    T3 --> D[Top bites per place]
    SQL & E & D --> S[TopBites service]
    S --> API[FastAPI<br/>/top-rated · /recommend]
    S --> UI[Streamlit<br/>filters, map, wishlist]
```

| Decision | Why |
|---|---|
| Bayesian average, prior of 20 reviews at the city mean | Shrinks small samples toward the mean; written in SQL so it runs unchanged on PostgreSQL |
| Only 4–5★ reviews count as "liked" | A 1★ visit is not a vote for more of the same |
| Time-ordered leave-last-out with a validation item | Mirrors production (predict the next visit); no tuning on the test set |
| Already-reviewed places never recommended | Recommending what someone has been to is free hit-rate, not value |
| Dish vocabulary on positive reviews, one vote per review | Transparent and fast over 500k reviews; known failure modes documented below |
| "Because you liked X" on every recommendation | From EASE weights: the wishlist item contributing most |
| PII: reviewer names dropped at read, user ids re-indexed, raw data never committed | Data minimisation |

## Quickstart

```bash
git clone https://github.com/swamilalit/TopBitesDiscoverer.git && cd TopBitesDiscoverer
uv venv && uv pip install -e ".[app,serve,dev]"

python -m topbites.data            # downloads ~43 MB, builds data/*.parquet (~35 s)
python -m topbites.recommend       # offline evaluation (~10 s on a laptop)
streamlit run app/streamlit_app.py
uvicorn topbites.api:app --port 8000
curl 'localhost:8000/top-rated?cuisine=Ethiopian&max_price=2&k=5'
```

Docker (one image, two entry points):

```bash
docker build -t topbites .
docker run -p 8000:8000 topbites                                                   # API
docker run -p 8501:8501 topbites streamlit run app/streamlit_app.py --server.address 0.0.0.0
```

CI runs lint and tests, builds the image (which downloads and builds the data), then calls `/top-rated` and `/recommend` on the running container before publishing it to GHCR.

## Project layout

```
src/topbites/
  data.py        download, food-place filter, PII removal, tables
  dishes.py      dish vocabulary and mention counting
  ranking.py     runs src/topbites/sql/top_rated.sql; vectorised Bayesian scores
  recommend.py   popularity, top-rated, item-kNN, EASE + leave-last-out evaluation
  service.py     one object behind the API and the app
  api.py         FastAPI
src/topbites/sql/top_rated.sql
app/streamlit_app.py
reports/         offline evaluation results
tests/           synthetic two-cluster data: ranking, SQL vs Python parity, no-leakage split, API
```

## Data

Google Local Data (2021), Washington DC 10-core subset, from Julian McAuley's lab at UC San Diego ([dataset page](https://mcauleylab.ucsd.edu/public_datasets/gdrive/googlelocal/)), released for research use. Price is Google's `$`–`$$$$` level, known for 81% of food places; places without one are hidden only when a price filter is set.

## Limitations

- **Offline ≠ online.** Hit-rate on held-out visits is a proxy; the real test is an A/B test on clicks or bookings. The service returns a `score` per item so a ranking experiment can be logged and analysed.
- 10-core data (every user and place has ≥10 reviews) makes recommendation easier than for brand-new users or places. New places get no personalised exposure (cold start) and rely on the top-rated view.
- Dish mining is keyword-based: it misses dishes outside the vocabulary and can't read "the fries were cold" correctly (only positive reviews are used to limit this).

## License

Code MIT. Built by [Lalit Swami](https://swamilalit.github.io) · [LinkedIn](https://www.linkedin.com/in/lalit-swami/)
