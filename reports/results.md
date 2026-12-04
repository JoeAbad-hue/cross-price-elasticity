# Results (simulated data)

## Own-price elasticity: naive vs full model vs truth

|             |   naive (own price only) |   full model |   true |
|:------------|-------------------------:|-------------:|-------:|
| tropicana   |                    -4.23 |        -2.62 |  -2.60 |
| minute.maid |                    -4.60 |        -3.10 |  -3.10 |
| dominicks   |                    -4.99 |        -3.40 |  -3.40 |

## Full matrix (rows respond, columns are the price that moves)

|             |   tropicana |   minute.maid |   dominicks |
|:------------|------------:|--------------:|------------:|
| tropicana   |       -2.62 |          0.68 |        0.27 |
| minute.maid |        0.98 |         -3.10 |        0.42 |
| dominicks   |        0.55 |          1.06 |       -3.40 |

The true value lies inside the 95% CI for 9 of 9 cells.

## Price sensitivity and store income

|             |   slope per 1 sd income |    se |
|:------------|------------------------:|------:|
| tropicana   |                   0.507 | 0.019 |
| minute.maid |                   0.562 | 0.019 |
| dominicks   |                   0.534 | 0.019 |
(true slope 0.55)

## 10% Tropicana price cut, per store-week

| brand       |   base_units |   change |
|:------------|-------------:|---------:|
| tropicana   |      10351.5 |   3289.0 |
| minute.maid |       8429.1 |   -825.7 |
| dominicks   |      11472.3 |   -647.9 |

- Tropicana gains 3,289 units. 45% of that comes from the other two brands, 55% is new to the category.
- Category revenue changes by +3.7%. If the retailer funds the cut, its gross margin changes by -12.7%.
