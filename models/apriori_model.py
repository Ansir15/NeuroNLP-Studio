from itertools import combinations

import pandas as pd


def _read_transactions(file_path):
    raw = pd.read_csv(file_path, header=None, dtype=str).fillna("")
    transactions = []

    for _, row in raw.iterrows():
        items = set()

        for cell in row:
            for item in str(cell).split(","):
                item = item.strip()
                if item:
                    items.add(item)

        if items:
            transactions.append(items)

    return transactions


def _support(itemset, transactions):
    count = sum(1 for transaction in transactions if itemset.issubset(transaction))
    return count / len(transactions)


def run_apriori(file_path, min_support=0.2, min_confidence=0.5):
    transactions = _read_transactions(file_path)

    if not transactions:
        return "No transactions found. Upload a CSV with transaction items."

    all_items = sorted(set().union(*transactions))
    frequent = {}

    for size in range(1, min(4, len(all_items)) + 1):
        for combo in combinations(all_items, size):
            itemset = frozenset(combo)
            support = _support(itemset, transactions)

            if support >= min_support:
                frequent[itemset] = support

    rules = []

    for itemset, itemset_support in frequent.items():
        if len(itemset) < 2:
            continue

        for size in range(1, len(itemset)):
            for antecedent_tuple in combinations(itemset, size):
                antecedent = frozenset(antecedent_tuple)
                consequent = itemset - antecedent
                antecedent_support = frequent.get(antecedent) or _support(antecedent, transactions)
                confidence = itemset_support / antecedent_support

                if confidence >= min_confidence:
                    consequent_support = frequent.get(consequent) or _support(consequent, transactions)
                    lift = confidence / consequent_support if consequent_support else 0
                    rules.append((antecedent, consequent, itemset_support, confidence, lift))

    if not rules:
        return (
            "No association rules found. Try a larger transaction CSV or repeated items. "
            "Current settings: min support 20%, min confidence 50%."
        )

    rules = sorted(rules, key=lambda item: (item[3], item[2], item[4]), reverse=True)
    lines = ["Association Rules:"]

    for antecedent, consequent, support, confidence, lift in rules[:15]:
        left = ", ".join(sorted(antecedent))
        right = ", ".join(sorted(consequent))
        lines.append(
            f"{left} -> {right} | support: {support:.2f}, "
            f"confidence: {confidence:.2f}, lift: {lift:.2f}"
        )

    return "\n".join(lines)
