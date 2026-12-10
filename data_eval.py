"""
data_eval.py: Data loading, bootstrap splits and evaluation metrics

Usage:
    from data_eval import load_products, bootstrap_splits, evaluate_candidates
    products = load_products("TVs-all-merged.json")
"""

import json
from itertools import combinations

import numpy as np


# ---------------------------------------------------------------------------
# 1. Loading
# ---------------------------------------------------------------------------
def load_products(path):
    """Turn the JSON data into one list of products.

    The raw file maps modelID -> list of product descriptions (one per shop
    that sells that TV). We flatten it so each product gets an integer index
    0..n-1. modelID is kept ONLY for evaluation.
    """
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    products = []
    for model_id, descriptions in raw.items():
        for d in descriptions:
            products.append({
                "shop": d["shop"],
                "title": d["title"],
                "features": d.get("featuresMap", {}), 
                "modelID": model_id,
            })
    return products


def true_duplicate_pairs(products, idx):
    """All real duplicate pairs in `idx` (a subset of product indices).

    Returns a set of (i, j) with i < j (original indices), where i and j
    share the same modelID. Grouping by modelID avoids looping over all
    n(n-1)/2 pairs.
    """
    groups = {}
    for i in idx:
        groups.setdefault(products[i]["modelID"], []).append(i) # looks like {"MODEL_123": [0, 4, 7]}
    pairs = set()
    for members in groups.values():
        for i, j in combinations(sorted(members), 2):
            pairs.add((i, j))
    return pairs


# ---------------------------------------------------------------------------
# 2. Bootstrap
# ---------------------------------------------------------------------------
def bootstrap_splits(n, n_boot=5, seed=42):
    """Yields (train_idx, test_idx) for each bootstrap.

    Draw n indices with replacement; the unique drawn indices form the
    training set (~63%).
    The never-drawn (out-of-bag) indices form the test set (~37%).
    Duplicates in the draw are dropped, since a product paired with itself is
    not a meaningful pair.
    """
    rng = np.random.default_rng(seed)
    all_idx = np.arange(n)
    for _ in range(n_boot):
        drawn = rng.choice(n, size=n, replace=True)
        train = np.unique(drawn)
        test = np.setdiff1d(all_idx, train)
        yield train, test


# ---------------------------------------------------------------------------
# 3. Metrics
# ---------------------------------------------------------------------------
def _norm(pairs):
    """Store every pair as (min, max) so (i, j) and (j, i) count once."""
    normalized_pairs = set()
    for i, j in pairs:
        normalized_pairs.add((min(i, j), max(i, j)))
    return normalized_pairs


def harmonic(a, b):
    """Harmonic mean of a and b, or 0 if both are 0.

    Used for F1 (precision and recall) and F1* (PQ and PC).
    """
    if a + b == 0:
        return 0.0
    else:
        return 2 * a * b / (a + b) 


def evaluate_candidates(candidates, gold, n_products):
    """Scalability metrics of the LSH step (candidate pairs).

    PQ (Pair Quality)  = duplicates found / comparisons made 
    PC (Pair Completeness)  = duplicates found / total duplicates
    F1* = harmonic mean of PQ and PC
    frac = comparisons made / (n choose 2)
    """
    candidates, gold = _norm(candidates), _norm(gold)
    n_comp = len(candidates)
    d_found = len(candidates & gold)
    pq = d_found / n_comp if n_comp else 0.0
    pc = d_found / len(gold) if gold else 0.0
    total_pairs = n_products * (n_products - 1) / 2
    return {
        "PQ": pq,
        "PC": pc,
        "F1_star": harmonic(pq, pc),
        "frac_comparisons": n_comp / total_pairs,
        "n_comparisons": n_comp,
    }


def evaluate_predictions(predicted, gold):
    """Final duplicate detection quality (pairs predicted as duplicates).

    TP = predicted dup & true dup, FP = predicted dup & not true dup,
    FN = true dup not predicted. Pairs never compared by LSH count as
    predicted non-duplicates, so missed duplicates there are FNs.
    """
    predicted, gold = _norm(predicted), _norm(gold)
    tp = len(predicted & gold)
    fp = len(predicted - gold)
    fn = len(gold - predicted)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": precision, "recall": recall,
            "F1": harmonic(precision, recall)}

