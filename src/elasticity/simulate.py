"""Simulated weekly store scanner data in the shape of the Dominick's
refrigerated orange juice panel (83 stores, about 120 weeks, three brands:
Tropicana, Minute Maid and the store brand).

Demand is generated from a known log-log model with own and cross-price
elasticities, feature-ad effects, store effects, seasonality and
income-dependent price sensitivity. The true elasticity matrix is exported
so estimates can be checked against it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BRANDS = ["tropicana", "minute.maid", "dominicks"]
BASE_PRICE = {"tropicana": 3.05, "minute.maid": 2.40, "dominicks": 1.85}
BASE_LOGMOVE = {"tropicana": 9.2, "minute.maid": 9.0, "dominicks": 9.3}

# rows = brand whose volume responds, columns = brand whose price changes
TRUE_E = pd.DataFrame(
    [[-2.60, 0.70, 0.25],
     [0.95, -3.10, 0.45],
     [0.55, 1.05, -3.40]],
    index=BRANDS, columns=BRANDS,
)
INCOME_SLOPE = 0.55   # own elasticity becomes less negative by this much per 1 sd of income
FEAT_OWN = 0.85
FEAT_CROSS = -0.12


def simulate(n_stores: int = 83, n_weeks: int = 121, seed: int = 1992) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    stores = pd.DataFrame({
        "store": np.arange(2, 2 + n_stores),
        "INCOME": rng.normal(10.6, 0.28, n_stores).round(3),     # log median income
        "AGE60": rng.beta(4, 18, n_stores).round(3),
        "HHLARGE": rng.beta(3, 25, n_stores).round(3),
        "store_fe": rng.normal(0, 0.35, n_stores),
    })
    stores["income_z"] = (stores.INCOME - stores.INCOME.mean()) / stores.INCOME.std()
    weeks = np.arange(40, 40 + n_weeks)
    season = 0.12 * np.sin(2 * np.pi * weeks / 52)

    rows = []
    for s in stores.itertuples():
        for wi, w in enumerate(weeks):
            prices, feats = {}, {}
            for b in BRANDS:
                promo = rng.random() < 0.22
                depth = rng.uniform(0.10, 0.30) if promo else 0.0
                prices[b] = BASE_PRICE[b] * (1 - depth) * np.exp(rng.normal(0, 0.03))
                # feature ads mostly run alongside price cuts
                feats[b] = int(rng.random() < (0.55 if promo else 0.04))
            for b in BRANDS:
                lm = BASE_LOGMOVE[b] + s.store_fe + season[wi]
                for c in BRANDS:
                    e = TRUE_E.loc[b, c] + (INCOME_SLOPE * s.income_z if b == c else 0)
                    lm += e * (np.log(prices[c]) - np.log(BASE_PRICE[c]))
                    lm += FEAT_OWN * feats[c] if b == c else FEAT_CROSS * feats[c]
                lm += rng.normal(0, 0.22)
                rows.append({"store": s.store, "week": w, "brand": b, "logmove": round(lm, 4),
                             "price": round(prices[b], 4), "feat": feats[b],
                             **{f"price_{c}": round(prices[c], 4) for c in BRANDS},
                             **{f"feat_{c}": feats[c] for c in BRANDS}})
    df = pd.DataFrame(rows).merge(stores.drop(columns=["store_fe"]), on="store")
    return df
