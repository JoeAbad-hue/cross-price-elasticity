"""Estimate the elasticity matrix with store fixed effects and clustered errors."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from .simulate import BRANDS


def _safe(b: str) -> str:
    return b.replace(".", "_")


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for b in BRANDS:
        df[f"lp_{_safe(b)}"] = np.log(df[f"price_{b}"])
        df[f"f_{_safe(b)}"] = df[f"feat_{b}"]
    df["income_z"] = (df.INCOME - df.INCOME.mean()) / df.INCOME.std()
    df["season_s"] = np.sin(2 * np.pi * df.week / 52)
    df["season_c"] = np.cos(2 * np.pi * df.week / 52)
    return df


def naive_own(df: pd.DataFrame) -> pd.Series:
    """What a quick pooled regression of volume on own price gives."""
    out = {}
    for b in BRANDS:
        d = df[df.brand == b]
        out[b] = smf.ols("logmove ~ np.log(price)", d).fit().params["np.log(price)"]
    return pd.Series(out)


def fit_brand(df: pd.DataFrame, brand: str, income_interaction: bool = False):
    d = df[df.brand == brand]
    lp = " + ".join(f"lp_{_safe(c)}" for c in BRANDS)
    ft = " + ".join(f"f_{_safe(c)}" for c in BRANDS)
    f = f"logmove ~ {lp} + {ft} + season_s + season_c + C(store)"
    if income_interaction:
        f += f" + lp_{_safe(brand)}:income_z"
    return smf.ols(f, d).fit(cov_type="cluster", cov_kwds={"groups": d["store"]})


def elasticity_matrix(df: pd.DataFrame):
    est, lo, hi = {}, {}, {}
    for b in BRANDS:
        m = fit_brand(df, b)
        ci = m.conf_int()
        names = [f"lp_{_safe(c)}" for c in BRANDS]
        est[b] = m.params[names].values
        lo[b] = ci.loc[names, 0].values
        hi[b] = ci.loc[names, 1].values
    # rows: brand whose volume responds; columns: brand whose price moves
    mk = lambda d: pd.DataFrame(d, index=BRANDS).T  # noqa: E731
    return mk(est), mk(lo), mk(hi)


def source_of_volume(E: pd.DataFrame, base_units: pd.Series, brand: str, price_change: float) -> pd.DataFrame:
    """Unit change for each brand after a price change on one brand.

    Uses the log-log model exactly: q_new = q * (1 + dp) ** E[:, brand].
    """
    factor = (1 + price_change) ** E[brand]
    delta = base_units * (factor - 1)
    return pd.DataFrame({"base_units": base_units, "change": delta})
