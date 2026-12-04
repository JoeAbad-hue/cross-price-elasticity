"""Estimate elasticities, compare with the simulated truth, and decompose a price cut.

Usage: python scripts/run_analysis.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from elasticity.model import _safe, elasticity_matrix, fit_brand, naive_own, prepare, source_of_volume  # noqa: E402
from elasticity.simulate import BASE_PRICE, BRANDS, INCOME_SLOPE, TRUE_E, simulate  # noqa: E402

FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})
LABEL = {"tropicana": "Tropicana", "minute.maid": "Minute Maid", "dominicks": "Dominick's"}
RETAIL_MARGIN = {"tropicana": 0.24, "minute.maid": 0.26, "dominicks": 0.42}  # retailer gross margin at regular price
CUT = -0.10


def main():
    raw = simulate()
    (ROOT / "data").mkdir(exist_ok=True)
    raw.to_csv(ROOT / "data" / "oj_simulated.csv", index=False)
    df = prepare(raw)

    naive = naive_own(df)
    E, lo, hi = elasticity_matrix(df)
    own = pd.DataFrame({"naive (own price only)": naive, "full model": np.diag(E),
                        "true": np.diag(TRUE_E)}, index=BRANDS)

    covered = ((lo.values <= TRUE_E.values) & (TRUE_E.values <= hi.values)).sum()

    # Heatmap
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    im = ax.imshow(E.values, cmap="RdBu", vmin=-3.5, vmax=3.5)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{E.iat[i, j]:.2f}\n[{lo.iat[i, j]:.2f}, {hi.iat[i, j]:.2f}]",
                    ha="center", va="center", fontsize=8, color="white" if abs(E.iat[i, j]) > 2 else "black")
    ax.set_xticks(range(3), [LABEL[b] for b in BRANDS])
    ax.set_yticks(range(3), [LABEL[b] for b in BRANDS])
    ax.set_xlabel("Price that changes")
    ax.set_ylabel("Volume that responds")
    ax.set_title("Estimated elasticities, 95% CI")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout(); fig.savefig(FIG / "elasticity_matrix.png"); plt.close(fig)

    # Income heterogeneity
    het = {}
    for b in BRANDS:
        m = fit_brand(df, b, income_interaction=True)
        het[b] = (float(m.params[f"lp_{_safe(b)}:income_z"]), float(m.bse[f"lp_{_safe(b)}:income_z"]))

    # Source of volume for a 10% Tropicana cut, from regular-price weeks
    regular = np.all([df[f"price_{b}"] > 0.9 * BASE_PRICE[b] for b in BRANDS], axis=0)
    no_feat = (df[[f"feat_{b}" for b in BRANDS]].sum(axis=1) == 0)
    reg = df[regular & no_feat]  # weeks with no promotion on any brand
    base_units = reg.assign(units=np.exp(reg.logmove)).groupby("brand").units.mean().reindex(BRANDS)
    sov = source_of_volume(E, base_units, "tropicana", CUT)
    gain = sov.loc["tropicana", "change"]
    from_comp = -sov.loc[["minute.maid", "dominicks"], "change"].sum()
    expansion = gain - from_comp

    # Retailer view: category revenue and gross margin per store-week (retailer funds the cut)
    price = pd.Series(BASE_PRICE).reindex(BRANDS)
    cost = price * (1 - pd.Series(RETAIL_MARGIN).reindex(BRANDS))
    new_price = price.copy(); new_price["tropicana"] *= 1 + CUT
    new_units = base_units + sov.change
    margin_before = ((price - cost) * base_units).sum()
    margin_after = ((new_price - cost) * new_units).sum()
    rev_before = (price * base_units).sum()
    rev_after = (new_price * new_units).sum()

    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    parts = [("From Minute Maid", -sov.loc["minute.maid", "change"]),
             ("From Dominick's", -sov.loc["dominicks", "change"]),
             ("New to category", expansion)]
    left = 0
    colors = ["#e09f3e", "#9e2a2b", "#3b6ea5"]
    for (lab, v), c in zip(parts, colors):
        ax.barh(["Tropicana gain"], [v], left=left, color=c, label=f"{lab}: {v:,.0f} ({v/gain:.0%})")
        left += v
    ax.set_xlabel("Units per store-week")
    ax.set_title("Where a 10% Tropicana price cut's volume comes from")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=1, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "source_of_volume.png"); plt.close(fig)

    summary = {
        "rows": len(raw), "stores": int(raw.store.nunique()), "weeks": int(raw.week.nunique()),
        "own_elasticities": own.round(3).to_dict(),
        "true_inside_ci": f"{covered}/9",
        "income_interaction": {b: {"est": round(v[0], 3), "se": round(v[1], 3)} for b, v in het.items()},
        "true_income_slope": INCOME_SLOPE,
        "tropicana_cut": {"gain_units": round(gain, 1), "from_competitors_share": round(from_comp / gain, 3),
                          "category_expansion_share": round(expansion / gain, 3),
                          "category_revenue_change": round(rev_after / rev_before - 1, 4),
                          "retailer_margin_change": round(margin_after / margin_before - 1, 4)},
    }
    (ROOT / "reports" / "summary.json").write_text(json.dumps(summary, indent=2))
    md = ["# Results (simulated data)", "",
          "## Own-price elasticity: naive vs full model vs truth", "", own.to_markdown(floatfmt=".2f"), "",
          "## Full matrix (rows respond, columns are the price that moves)", "", E.to_markdown(floatfmt=".2f"), "",
          f"The true value lies inside the 95% CI for {covered} of 9 cells.", "",
          "## Price sensitivity and store income", "",
          pd.DataFrame(het, index=["slope per 1 sd income", "se"]).T.to_markdown(floatfmt=".3f"),
          f"(true slope {INCOME_SLOPE})", "",
          "## 10% Tropicana price cut, per store-week", "", sov.to_markdown(floatfmt=".1f"), "",
          f"- Tropicana gains {gain:,.0f} units. {from_comp/gain:.0%} of that comes from the other two brands, "
          f"{expansion/gain:.0%} is new to the category.",
          f"- Category revenue changes by {rev_after/rev_before-1:+.1%}. If the retailer funds the cut, its gross margin changes by {margin_after/margin_before-1:+.1%}."]
    (ROOT / "reports" / "results.md").write_text("\n".join(md) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
