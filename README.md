# Cross-price effects: where does a price cut's volume come from?

A 10% price cut on a leading brand sells more units, but how many of them are genuinely new to the category? The rest come out of the shopper's other options, including the retailer's own higher-margin store brand. This project estimates the full own- and cross-price elasticity matrix for three orange juice brands, then turns it into a source-of-volume and margin answer for a specific promotion.

> **About the data.** `src/elasticity/simulate.py` generates the data. It is weekly store-level scanner data shaped like the Dominick's refrigerated orange juice panel: 83 stores, 121 weeks, Tropicana, Minute Maid and the Dominick's store brand, with price, feature-ad flags and store demographics. Demand comes from a known log-log model, so the estimates can be checked against the true elasticities.

## Headline results

**1. A quick regression gets elasticity badly wrong.** Feature ads usually run alongside price cuts, so regressing volume on own price alone credits the ad's effect to the price.

| Own-price elasticity | Naive (own price only) | Full model | True |
|---|---|---|---|
| Tropicana | -4.23 | **-2.62** | -2.60 |
| Minute Maid | -4.60 | **-3.10** | -3.10 |
| Dominick's | -4.99 | **-3.40** | -3.40 |

The naive estimates overstate price sensitivity by about 60%, which would make deeper discounts look far more attractive than they are.

**2. The full matrix recovers the truth.** It includes all three prices, all three feature flags, store fixed effects, seasonality and store-clustered standard errors. The true value lies inside the 95% CI for all 9 cells.

![Elasticity matrix](reports/figures/elasticity_matrix.png)

**3. Only 55% of a Tropicana cut's extra volume is new to the category.** The other 45% is switching, a quarter from Minute Maid and a fifth from the store brand.

![Source of volume](reports/figures/source_of_volume.png)

**4. Category revenue rises, but the retailer's margin falls.** A 10% Tropicana cut lifts category revenue by 3.7%. If the retailer funds the discount, its category gross margin falls by **12.7%**, because it gives up margin on every Tropicana unit and loses higher-margin store-brand sales. The case for the promotion therefore rests on manufacturer funding or on traffic effects outside this category.

**5. Wealthier stores are less price-sensitive.** Own-price elasticity becomes about 0.5 less negative per standard deviation of store income, consistently across all three brands. That supports zone pricing, with shallower promotions in high-income stores.

The full tables are in [`reports/results.md`](reports/results.md).

## Method

For each brand *i*, using the store × week panel:

```
log(units_i) = Σ_j β_ij · log(price_j) + Σ_j γ_ij · feature_j + seasonality + store_FE + ε
```

- β_ij is the elasticity of brand *i*'s volume with respect to brand *j*'s price.
- Standard errors are clustered by store, since weeks within a store are correlated.
- An extended model adds `log(price_i) × income_z` to measure how price sensitivity varies with store income.
- The source-of-volume split applies the estimated matrix to promotion-free baseline weeks, using the exact log-log form `q·((1+Δp)^β − 1)` rather than a linear approximation.

## Run it

```bash
pip install -r requirements.txt
python scripts/run_analysis.py   # about 5 seconds
python -m pytest -q
```

## Layout

```
src/elasticity/simulate.py   scanner-panel generator with a known elasticity matrix
src/elasticity/model.py      naive model, fixed-effects matrix, source-of-volume
scripts/run_analysis.py      estimates, figures, retailer margin scenario
tests/                       checks recovery of the true matrix and the naive bias
```
