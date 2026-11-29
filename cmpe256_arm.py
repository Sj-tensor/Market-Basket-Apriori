# -*- coding: utf-8 -*-
"""
CMPE 256 - Market Basket Analysis with the Apriori algorithm.

1. Group the training rows by order_id -> one transaction per order.
2. Run Apriori (MIN_SUP = 0.0045) to get association rules.
3. Use the rules to predict the missing items of each test basket.
4. Check the predictor on held-out orders (hit rate).

Run:  uv run python cmpe256_arm.py
"""
import random
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from apyori import apriori

MIN_SUP = 0.0045      # given by the assignment
MIN_CONF = 0.2        # not given; same value as the starter code
MIN_LIFT = 1.0        # keep only positive associations
TRAIN = Path("data/TRAIN-ARULES.csv")
TEST = Path("data/testarules.csv")
OUT = Path("output")


def load_transactions(path: Path) -> list[list[str]]:
    df = pd.read_csv(path)
    return df.groupby("order_id")["product_name"].apply(list).tolist()


def mine_rules(transactions: list[list[str]]) -> pd.DataFrame:
    results = apriori(transactions, min_support=MIN_SUP, min_confidence=MIN_CONF,
                      min_lift=MIN_LIFT, min_length=2)
    rows = []
    for itemset in results:
        for stat in itemset.ordered_statistics:
            if not stat.items_base:          # skip rules like {} -> {X}
                continue
            rows.append({
                "antecedent": frozenset(stat.items_base),
                "consequent": frozenset(stat.items_add),
                "support": itemset.support,
                "confidence": stat.confidence,
                "lift": stat.lift,
            })
    rules = pd.DataFrame(rows)
    return rules.sort_values(["confidence", "lift"], ascending=False).reset_index(drop=True)


def predict(basket: list[str], rules: pd.DataFrame, k: int, popular: list[str]) -> list[tuple[str, dict]]:
    """Return k new items for the basket, each with the best rule that predicts it.

    A rule can fire when all its antecedent items are in the basket. We use rules with one
    consequent item that is not already in the basket, and rank by confidence, then lift.
    If too few rules fire, we fill with the most popular items.
    """
    have = set(basket)
    picks = {}
    for r in rules.itertuples():
        if len(r.consequent) != 1 or not r.antecedent <= have:
            continue
        item = next(iter(r.consequent))
        if item not in have and item not in picks:
            picks[item] = {"rule": f"{sorted(r.antecedent)} -> {item}", "support": r.support,
                           "confidence": r.confidence, "lift": r.lift}
        if len(picks) == k:
            break
    for item in popular:
        if len(picks) == k:
            break
        if item not in have and item not in picks:
            picks[item] = {"rule": "fallback: most popular item", "support": None,
                           "confidence": None, "lift": None}
    return list(picks.items())


def popular_items(transactions: list[list[str]]) -> list[str]:
    return pd.Series([i for t in transactions for i in t]).value_counts().index.tolist()


def hit_rate(transactions: list[list[str]], k: int = 2, seed: int = 256) -> dict:
    """Train on 80% of orders. For each test order, hide one item and check if it is in the top-k."""
    rng = random.Random(seed)
    tx = transactions[:]
    rng.shuffle(tx)
    cut = int(0.8 * len(tx))
    train, test = tx[:cut], [t for t in tx[cut:] if len(t) >= 2]
    rules, pop = mine_rules(train), popular_items(train)
    hits = rule_hits = base = 0
    for t in test:
        hidden = rng.choice(t)
        base += hidden in pop[:k]  # baseline: always guess the top-k popular items
        basket = [i for i in t if i != hidden]
        preds = predict(basket, rules, k, pop)
        if hidden in [p for p, _ in preds]:
            hits += 1
        rule_hits += any(info["confidence"] is not None for _, info in preds)
    return {"test_orders": len(test), f"hit@{k}": hits / len(test),
            f"popularity_baseline_hit@{k}": base / len(test), "orders_with_a_rule": rule_hits / len(test)}


def plot_rules(rules: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(8, 5))
    sc = ax.scatter(rules["support"], rules["confidence"], c=rules["lift"], cmap="viridis", s=12, alpha=0.7)
    fig.colorbar(sc, label="lift")
    ax.set_xscale("log")
    ax.set_xlabel("support (log scale)")
    ax.set_ylabel("confidence")
    ax.set_title(f"{len(rules)} association rules (MIN_SUP={MIN_SUP})")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    OUT.mkdir(exist_ok=True)
    transactions = load_transactions(TRAIN)
    print(f"Transactions (orders): {len(transactions)}")
    print(f"Min support {MIN_SUP} = itemset in at least {MIN_SUP * len(transactions):.1f} orders\n")

    rules = mine_rules(transactions)
    print(f"Association rules found: {len(rules)}\n")
    print("Top 10 rules by confidence:")
    for r in rules.head(10).itertuples():
        print(f"  Rule: {sorted(r.antecedent)} -> {sorted(r.consequent)}")
        print(f"        Support: {r.support:.4f}  Confidence: {r.confidence:.3f}  Lift: {r.lift:.2f}")

    out = rules.assign(antecedent=rules["antecedent"].map(lambda s: " + ".join(sorted(s))),
                       consequent=rules["consequent"].map(lambda s: " + ".join(sorted(s))))
    out.to_csv(OUT / "association_rules.csv", index=False)
    plot_rules(rules, OUT / "rules_scatter.png")

    # ---- predict the test baskets ----
    pop = popular_items(transactions)
    test = pd.read_csv(TEST, dtype=str)
    filled = test.copy()
    print("\nPredictions for the test baskets:")
    for idx, row in test.iterrows():
        basket = [v for v in row if pd.notna(v)]
        empty = [c for c in test.columns if pd.isna(row[c])]
        preds = predict(basket, rules, len(empty), pop)
        print(f"  Basket: {basket}")
        for col, (item, info) in zip(empty, preds):
            filled.at[idx, col] = item
            conf = f"confidence {info['confidence']:.3f}, lift {info['lift']:.1f}" if info["confidence"] else ""
            print(f"    {col} = {item}   [{info['rule']}] {conf}")
    filled.to_csv(OUT / "test_predictions.csv", index=False)

    # ---- validate the predictor ----
    print("\nValidation (80/20 split, hide one item per test order):")
    for k, v in hit_rate(transactions).items():
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")
    print(f"\nSaved: {OUT}/association_rules.csv, {OUT}/test_predictions.csv, {OUT}/rules_scatter.png")


if __name__ == "__main__":
    main()
