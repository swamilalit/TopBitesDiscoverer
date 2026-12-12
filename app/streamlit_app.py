"""Streamlit app: best places overall, places for you, and what to order.

streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from topbites.data import load
from topbites.service import Filters, TopBites

st.set_page_config(page_title="TopBites: Washington DC", layout="wide")
PRICE = {None: "any", 1: "$", 2: "$$", 3: "$$$", 4: "$$$$"}


@st.cache_resource
def service() -> TopBites:
    return TopBites(load())


svc = service()
st.title("TopBites: where to eat in Washington DC, and what to order")

with st.sidebar:
    cuisine = st.selectbox(
        "Cuisine", [None, *sorted(svc.cuisines())], format_func=lambda c: c or "any"
    )
    max_price = st.select_slider(
        "Max price", options=[None, 1, 2, 3, 4], format_func=lambda p: PRICE[p]
    )
    st.caption(
        "Price is Google's $-$$$$ level; places without a price level are hidden "
        "when a max price is set."
    )
filters = Filters(cuisine, max_price)


def show(df: pd.DataFrame) -> None:
    df = df.copy()
    df["price"] = df["price_level"].map(lambda p: PRICE.get(None if pd.isna(p) else int(p)))
    df["order this"] = [", ".join(svc.top_bites(int(i))) for i in df["item"]]
    cols = [
        c
        for c in [
            "name",
            "cuisine",
            "price",
            "bayes_rating",
            "n_reviews",
            "because_you_liked",
            "order this",
        ]
        if c in df
    ]
    st.dataframe(df[cols], hide_index=True, use_container_width=True)
    loc = svc.restaurants.loc[df["item"], ["latitude", "longitude"]].dropna()
    if not loc.empty:
        st.map(loc, size=30)


top, foryou = st.tabs(["Best overall", "For you"])
with top:
    st.caption(
        "Bayesian average: every place starts with 20 virtual reviews at the city "
        "mean, so a handful of 5-star reviews can't beat a long track record."
    )
    show(svc.top_rated(filters, k=20))

with foryou:
    st.caption(
        "Add places you liked (your wishlist). Recommendations come from what people "
        "with similar taste liked next (EASE model)."
    )
    query = st.text_input("Search a place you liked", "Ben's Chili Bowl")
    matches = svc.search(query) if query else svc.restaurants.head(0)
    picks = st.multiselect(
        "Places you liked",
        matches["item"].tolist(),
        format_func=lambda i: svc.restaurants.loc[i, "name"],
        default=matches["item"].tolist()[:1],
    )
    if "wishlist" not in st.session_state:
        st.session_state.wishlist = []
    if st.button("Add to my list") and picks:
        st.session_state.wishlist = sorted(set(st.session_state.wishlist) | set(picks))
    liked = st.session_state.wishlist or picks
    if liked:
        st.write("Your list: " + ", ".join(svc.restaurants.loc[liked, "name"]))
        show(svc.recommend(list(liked), filters, k=10))
