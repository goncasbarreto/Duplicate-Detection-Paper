"""
classifier.py -- final duplicate detection on the LSH candidate pairs.

Pipeline per bootstrap and per (b, r):
  1. LSH candidates (final representation: title MW + attribute tokens,
     frequency cut-off, brand blocking) on the TRAIN and on the TEST products;
  2. similarity features for every candidate pair. No rules about model
     numbers: every title word is an ordinary word, rare words get more weight
     through IDF, and model words are also matched approximately (as in MSM);
  3. a classifier fitted on the train candidates (labels: same modelID); the
     probability threshold maximises F1 on out-of-fold train predictions;
  4. predict the test candidates and compute F1 on the test set.
     Duplicates that LSH never proposed count as false negatives.
Optional step 5: shop-constrained clustering (transitivity) of the predictions.

Usage:  python classifier.py
"""

import math
import re
from collections import Counter
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict

from attributes import (build_brand_list, extract_attributes, attribute_tokens, compare,
                        fit_tolerances)
from data_eval import (load_products, true_duplicate_pairs, bootstrap_splits,
                       evaluate_candidates, evaluate_predictions)
from lsh import minhash_signatures, lsh_candidates
from representation import title_model_words, drop_common_tokens, clean_text
from run_lsh import brand_filter, add_literature, K, MAX_SHARE

HERE = Path(__file__).parent
N_BOOT = 20
CONFIGS = [(40, 15), (50, 12), (60, 10), (75, 8), (100, 6), (120, 5), (150, 4)]
NUMERIC = ["size", "width", "height", "depth", "power", "weight"]   # also compared continuously
SHOP_NAMES = re.compile(r"newegg\.com|best buy|bestbuy|thenerds\.net|amazon\.com")


def make_model(name):
    """Return a new, untrained classifier: 'logistic regression' or 'gradient boosting'."""
    if name == "logistic regression":
        return LogisticRegression(max_iter=3000)
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                         l2_regularization=1.0, random_state=0)


# ---------------------------------------------------------------------------
# Product-level preprocessing (done once; uses no labels)
# ---------------------------------------------------------------------------
def idf_weights(token_sets):
    """IDF of every token: log(n / number of products that contain it).
    Rare tokens (e.g. a model series) get a high weight, common ones a low one."""
    n = len(token_sets)
    df = Counter(t for tokens in token_sets for t in tokens)
    return {t: math.log(n / c) for t, c in df.items()}


def clean_title(title):
    """Lower-case title without shop names or punctuation (dots are kept)."""
    t = clean_text(title)
    t = SHOP_NAMES.sub(" ", t)
    t = re.sub(r"[^a-z0-9. ]", " ", t)
    return " ".join(t.split())      # remove double spaces

def title_trigrams(t):
    """All 3-character pieces of a title: 'lg tv' -> {'lg ', 'g t', ' tv'}."""
    return {t[k:k + 3] for k in range(len(t) - 2)}

def prepare(products):
    """Compute everything the method needs per product, once, before the bootstraps.

    This covers the attributes, title words, model words, feature-value words,
    title trigrams, IDF weights and min-hash signatures. No labels are used.
    products: list from load_products
    Returns: dict with one list (or array) per item above
    """
    brand_list = build_brand_list(products)
    attrs = [extract_attributes(p, brand_list) for p in products]
    fit_tolerances(attrs)
    mw = [title_model_words(p["title"]) for p in products]
    lsh_tokens = drop_common_tokens([m | attribute_tokens(a) for m, a in zip(mw, attrs)], MAX_SHARE)

    titles = [clean_title(p["title"]) for p in products]
    words = [set(t.split()) for t in titles]
    values = [{w for v in p["features"].values() for w in clean_text(v).split()} for p in products]
    return {
        "attrs": attrs, "brands": [a["brand"] for a in attrs],
        "shops": [p["shop"] for p in products],
        "mw": mw, "words": words, "values": values,
        "grams": [title_trigrams(t) for t in titles],
        "idf_mw": idf_weights(mw), "idf_words": idf_weights(words), "idf_values": idf_weights(values),
        "sig": minhash_signatures(lsh_tokens, k=K, seed=0),
    }


# ---------------------------------------------------------------------------
# Pair features
# ---------------------------------------------------------------------------
def jaccard(a, b):
    """Jaccard similarity of two sets: shared / total. 0 if both are empty."""
    return len(a & b) / len(a | b) if a | b else 0.0


def weighted_jaccard(a, b, w):
    """Jaccard similarity where each token counts with its IDF weight.

    Sharing a rare token counts more than sharing a common one.
    a, b: token sets
    w: dict token -> IDF weight
    """
    union = sum(w[t] for t in a | b)
    return sum(w[t] for t in a & b) / union if union else 0.0


def tfidf_cosine(a, b, w):
    """Cosine similarity of two word sets, each word counted once and weighted by its IDF.

    a, b: word sets
    w: dict word -> IDF weight
    """
    norm = math.sqrt(sum(w[t] ** 2 for t in a)) * math.sqrt(sum(w[t] ** 2 for t in b))
    return sum(w[t] ** 2 for t in a & b) / norm if norm else 0.0


def char_trigrams(word):
    """All 3-letter pieces of a word, with '#' added at both ends.

    Example: 'lg' -> {'#lg', 'lg#'}
    """
    w = f"#{word}#"
    return {w[k:k + 3] for k in range(len(w) - 2)}


def best_model_word_match(a, b, idf):
    """Approximate matching of title model words, as in MSM: the most similar
    pair of model words (3-gram Jaccard) and how rare that pair is (mean IDF).
    Catches spelling variants such as 'un55es8000' vs 'un55es8000fxza'."""
    best, rarity = 0.0, 0.0
    for x in a:
        for y in b:
            gx, gy = char_trigrams(x), char_trigrams(y)
            s = len(gx & gy) / len(gx | gy)
            r = (idf[x] + idf[y]) / 2
            if s > best or (s == best and r > rarity): # on a tie, keep the rarest pair, this increases F1 by quite a bit
                best, rarity = s, r
    return [best, rarity]


def relative_difference(a, b):
    """|a - b| / max(a, b); for weights (several values) the closest pair.
    NaN when unknown, which gradient boosting handles natively."""
    if a is None or b is None:
        return np.nan
    if isinstance(a, tuple):
        return min(abs(x - y) / max(x, y) for x in a for y in b)
    return abs(a - b) / max(a, b) if max(a, b) else 0.0


def pair_features(i, j, d):
    """Features for the product pair (i, j).

    Text similarities, attribute agreement (+1 agree, -1 conflict, 0 unknown),
    relative differences of numeric attributes, and whether both come from the same shop.
    d: output of prepare
    Returns: dict feature name -> value
    """
    ai, aj = d["attrs"][i], d["attrs"][j]
    f = {}
    f["title_tfidf_cosine"] = tfidf_cosine(d["words"][i], d["words"][j], d["idf_words"])
    f["mw_weighted_jaccard"] = weighted_jaccard(d["mw"][i], d["mw"][j], d["idf_mw"])
    f["title_trigram_jaccard"] = jaccard(d["grams"][i], d["grams"][j])
    f["best_mw_match"], f["best_mw_rarity"] = best_model_word_match(d["mw"][i], d["mw"][j], d["idf_mw"])
    f["values_weighted_jaccard"] = weighted_jaccard(d["values"][i], d["values"][j], d["idf_values"])

    # attribute agreement: +1 agree, -1 conflict, 0 unknown (brand is handled by blocking)
    agree = {k: compare(k, ai[k], aj[k]) for k in ai if k != "brand"}
    known = [x for x in agree.values() if x != 0]
    f["mean_agreement"] = sum(known) / len(known) if known else 0.0
    f["n_compared"] = len(known)
    for k, x in agree.items():
        f["agree_" + k] = x

    for k in NUMERIC:
        f["reldiff_" + k] = relative_difference(ai[k], aj[k])
    f["same_shop"] = int(d["shops"][i] == d["shops"][j])
    return f


def candidates(idx, b, r, d):
    """LSH candidate pairs among the products in idx, after brand blocking.

    idx: product indices (the train or the test set)
    b, r: number of bands and rows per band
    d: output of prepare
    Returns: sorted list of pairs (i, j)
    """
    cand = lsh_candidates(d["sig"][:, idx], b, r, index=idx)
    return sorted(brand_filter(cand, d["brands"]))


# ---------------------------------------------------------------------------
# Classifier and clustering
# ---------------------------------------------------------------------------
def fit_and_predict(model_name, train_cand, train_gold, test_cand, d):
    """Train on the train candidates and predict the test candidates.

    The probability threshold is the one with the highest F1 on
    out-of-fold predictions of the training pairs.
    Returns: set of predicted duplicate pairs, and a list of
             (probability, pair) from most to least confident
    """
    X = np.array([list(pair_features(i, j, d).values()) for i, j in train_cand], dtype=float)    
    Xt = np.array([list(pair_features(i, j, d).values()) for i, j in test_cand], dtype=float)
    if model_name == "logistic regression":       # cannot handle NaN: unknown -> 0
        X, Xt = np.nan_to_num(X), np.nan_to_num(Xt)
    y = np.array([p in train_gold for p in train_cand])

    # threshold: maximise F1 on out-of-fold predictions of the training pairs
    p_oof = cross_val_predict(make_model(model_name), X, y, cv=3, method="predict_proba")[:, 1]
    best, best_f1 = 0.5, -1
    for th in np.arange(0.05, 0.95, 0.025):
        predicted = {pair for pair, prob in zip(train_cand, p_oof) if prob >= th}
        f1 = evaluate_predictions(predicted, train_gold)["F1"]
        if f1 > best_f1:
            best, best_f1 = th, f1

    clf = make_model(model_name).fit(X, y)
    p_test = clf.predict_proba(Xt)[:, 1]
    scored = sorted(((q, p) for p, q in zip(test_cand, p_test) if q >= best), reverse=True)
    return {p for _, p in scored}, scored


def shop_constrained_clustering(scored, shops):
    """Transitivity: merge predicted pairs into clusters, most confident first,
    but never put two listings of the same shop in one cluster. Every pair
    inside a cluster is then predicted as a duplicate."""
    cluster, members = {}, {}            # product -> cluster id, cluster id -> set of products
    for _, (i, j) in scored:             # most confident pair first
        for x in (i, j):
            if x not in cluster:
                cluster[x] = x
                members[x] = {x}
        ci, cj = cluster[i], cluster[j]
        if ci == cj:
            continue
        if {shops[x] for x in members[ci]} & {shops[x] for x in members[cj]}:
            continue                     # would put two listings of one shop together
        for x in members[cj]:            # move cluster cj into ci
            cluster[x] = ci
        members[ci] |= members.pop(cj)
    pairs = set()
    for group in members.values():
        pairs.update(combinations(sorted(group), 2))
    return pairs

# ---------------------------------------------------------------------------
def main():
    """Run the full method over all bootstraps and (b, r) settings, save the results and the plot."""
    products = load_products(HERE / "TVs-all-merged.json")
    d = prepare(products)

    rows = []
    for boot, (train, test) in enumerate(bootstrap_splits(len(products), n_boot=N_BOOT)):
        gold_tr = true_duplicate_pairs(products, train)
        gold_te = true_duplicate_pairs(products, test)
        for b, r in CONFIGS:
            cand_tr, cand_te = candidates(train, b, r, d), candidates(test, b, r, d)
            lsh = evaluate_candidates(cand_te, gold_te, n_products=len(test))
            base = {"bootstrap": boot, "b": b, "r": r,
                    "frac_comparisons": lsh["frac_comparisons"], "PC": lsh["PC"]}
            for model in ("logistic regression", "gradient boosting"):
                pred, scored = fit_and_predict(model, cand_tr, gold_tr, cand_te, d)
                rows.append({**base, "method": model, **evaluate_predictions(pred, gold_te)})
                if model == "gradient boosting":
                    clustered = shop_constrained_clustering(scored, d["shops"])
                    rows.append({**base, "method": "gradient boosting + clustering",
                                 **evaluate_predictions(clustered, gold_te)})

    df = pd.DataFrame(rows)
    df.to_csv(HERE / "classifier_results_per_bootstrap.csv", index=False)
    avg = (df.groupby(["method", "b", "r"], as_index=False)
             .agg(frac_comparisons=("frac_comparisons", "mean"), PC=("PC", "mean"),
                  precision=("precision", "mean"), recall=("recall", "mean"),
                  F1=("F1", "mean"), F1_sd=("F1", "std"))
             .sort_values(["method", "frac_comparisons"]))
    print(avg.round(3).to_string(index=False))
    plot(avg)


def plot(avg, out=HERE / "f1_vs_fraction.png"):
    """Plot F1 against the fraction of comparisons for each method, together with the results reported in earlier papers."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    gb = avg[avg.method == "gradient boosting"]
    # upper bound: a perfect classifier on the candidates -> F1 = 2 PC / (1 + PC)
    ax.plot(gb["frac_comparisons"], 2 * gb["PC"] / (1 + gb["PC"]), ls="-.", lw=1.2,
            color="#1baf7a", label="upper bound (perfect classifier)")
    colors = {"gradient boosting": "#2a78d6", "gradient boosting + clustering": "#eb6834",
              "logistic regression": "#eda100"}
    for name, col in colors.items():
        g = avg[avg.method == name]
        ax.plot(g["frac_comparisons"], g["F1"], marker="o", ms=4, lw=2, color=col, label=f"{name}")
    add_literature(ax, "F1")
    ax.set_xscale("log")
    ax.set_xlabel("Fraction of comparisons (log scale)")
    ax.set_ylabel("F1")
    ax.set_ylim(0, 1)
    ax.grid(alpha=.3)
    ax.legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    print("saved", out)


if __name__ == "__main__":
    main()