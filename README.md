# Market Basket Analysis — Apriori Algorithm

CMPE 256 (Recommender Systems). This project uses the **Apriori algorithm** on real retail orders. It finds association rules, then uses them to **predict the next items** in a shopping basket.

## Answer

The test basket has 3 items. Item4 and Item5 are empty. The predictions are:

| Item1 | Item2 | Item3 | **Item4 (predicted)** | **Item5 (predicted)** |
|---|---|---|---|---|
| Dark Chocolate Minis | Organic Pink Lemonade Bunny Fruit Snacks | Peach-Pear Sparkling Water | **Sparkling Water, Natural Mango Essenced** | **Organic Heritage Flakes Cereal** |

The rules that made each prediction:

| Prediction | Rule | Support | Confidence | Lift |
|---|---|---|---|---|
| Item4 | {Dark Chocolate Minis, Organic Pink Lemonade Bunny Fruit Snacks, Peach-Pear Sparkling Water} → Sparkling Water, Natural Mango Essenced | 0.0106 | **0.937** | 70.0 |
| Item5 | {Organic Pink Lemonade Bunny Fruit Snacks, Peach-Pear Sparkling Water} → Organic Heritage Flakes Cereal | 0.0106 | **0.789** | 25.4 |

What this means: 93.7% of past orders with all 3 test items also had the mango sparkling water. That is 70 times more often than chance (lift = 70).

## How it works

```mermaid
flowchart LR
    A[(TRAIN-ARULES.csv<br/>12,963 rows<br/>order_id · user_id · product_name)] --> B[Group by order_id<br/>1,418 transactions]
    B --> C[Apriori<br/>MIN_SUP = 0.0045<br/>MIN_CONF = 0.2 · MIN_LIFT = 1]
    C --> D[(5,459 rules<br/>association_rules.csv)]
    T[(testarules.csv<br/>basket with empty slots)] --> E
    D --> E[Predict<br/>rules whose left side is in the basket<br/>rank by confidence, then lift]
    E --> F[(test_predictions.csv<br/>Item4, Item5 filled)]
    D --> V[Validate<br/>80/20 split · hide one item]
```

1. **Transactions.** Each `order_id` is one transaction. Its items form the basket.
2. **Apriori.** It finds every itemset that appears in at least 0.45% of orders. With 1,418 orders, that means 7 or more orders. Then it builds rules `A → B` from those itemsets.
   - **Support** = share of orders that have both A and B.
   - **Confidence** = P(B | A). Of the orders with A, how many also have B.
   - **Lift** = confidence ÷ P(B). Above 1 means A makes B more likely.
3. **Prediction.** For a basket, use only rules whose left side (A) is fully in the basket. The right side (B) must be one new item. Rank the rules by confidence, then lift. Take one new item for each empty slot. If no rule fits, use the most popular items.

**Parameters.** `MIN_SUP = 0.0045` comes from the assignment. The assignment does not give a confidence or lift limit. I used `MIN_CONF = 0.2`, the same value as the starter code. I used `MIN_LIFT = 1.0` to keep only positive links. Both predicted rules are far above these limits, so this choice does not change the answer.

## Results

| | |
|---|---|
| Transactions (orders) | 1,418 |
| Unique products | 3,541 |
| Users | 100 |
| Items per order | median 8, max 46 |
| Frequent itemsets | sizes 1 to 6 |
| Association rules (conf ≥ 0.2, lift ≥ 1) | **5,459** |
| Median rule confidence / lift | 0.60 / 60.7 |

Top rules by confidence (full list in `output/association_rules.csv`):

| Rule | Support | Confidence | Lift |
|---|---|---|---|
| Chocolate Peppermint Stick Bar → Imported Mineral Water | 0.0049 | 1.000 | 202.6 |
| Organic Cottage Cheese Blueberry Acai Chia → Organic Strawberry Chia Lowfat 2% Cottage Cheese | 0.0056 | 1.000 | 177.3 |
| {Antimo Caputo Flour, Strawberry Preserves} → Hazelnut Bite Size Wafer Cookies | 0.0049 | 1.000 | 177.3 |
| Organic String Cheese → Pistachios | 0.0056 | 1.000 | 157.6 |
| {Gluten Free Mushroom Risotto Bowl, Vanilla Skyr Nonfat Yogurt} → Organic Dried Granny Apple Chips | 0.0049 | 1.000 | 157.6 |

![Support vs confidence of all rules, colored by lift](output/rules_scatter.png)

Most rules have low support and very high lift. This is normal for this data. There are only 100 users, and they buy the same items again and again: 72% of all rows are items that the same user bought in 2 or more orders. So the rules mostly capture **each user's repeat habits**. The test basket is a good example. All 3 test items come from the same order, which also had the mango sparkling water.

### Validation

To check that the rules really predict items, I trained on 80% of the orders. For each of the other 20% (267 orders), I hid one random item. Then I checked if that item was in the top 2 predictions.

| Method | Hit@2 |
|---|---|
| **Apriori rules** | **0.131** |
| Baseline: always guess the 2 most popular items | 0.034 |

The rules are about **4 times better** than the popularity baseline. At least one rule fired for 82% of the held-out orders.

## Run it

Needs Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python cmpe256_arm.py
```

Output files:

| File | What it is |
|---|---|
| `output/association_rules.csv` | All 5,459 rules with support, confidence, and lift |
| `output/test_predictions.csv` | The test file with Item4 and Item5 filled in |
| `output/rules_scatter.png` | Chart of all rules |
| `output/run_log.txt` | Full console output |

## Files

```
cmpe256_arm.py            all code: load → Apriori → predict → validate
data/TRAIN-ARULES.csv     training orders (from the course)
data/testarules.csv       test basket (from the course)
output/                   results
```
