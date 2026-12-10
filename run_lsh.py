"""
run_lsh.py -- LSH ablation: evaluate the candidate-generation step over
bootstraps for several representations and plot the trade-off.

Variants (each adds one step to the previous one):
  1. reimplementation of MSMP   model words from the title
  2. + attribute tokens         union with brand=, size=, resolution=, panel= tokens
  3. + frequency cut-off        drop tokens that occur in > 30% of products
  4. + brand blocking           never compare two products with different known brands

For every bootstrap and every (b, r) with b * r = k we compute, on the TEST set,
PQ, PC, F1* and the fraction of comparisons (pairs compared / all possible pairs).

Usage:  python run_lsh.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from attributes import build_brand_list, extract_attributes, attribute_tokens
from data_eval import (load_products, true_duplicate_pairs, bootstrap_splits,
                       evaluate_candidates)
from lsh import minhash_signatures, lsh_candidates, band_configs
from representation import title_model_words, drop_common_tokens

HERE = Path(__file__).parent
K = 600           # signature length; 600 has many divisors -> many (b, r)
N_BOOT = 20        # brief asks for >= 5; raise for the final runs
MAX_R = 30        # beyond this almost no candidates are left
MAX_SHARE = 0.30  # frequency cut-off for tokens


def brand_filter(candidates, brands):
    """Brand blocking: drop pairs whose brands are both known and differ.
    An unknown brand (None) is neutral and is compared with everything."""
    return {(i, j) for (i, j) in candidates
            if brands[i] is None or brands[j] is None or brands[i] == brands[j]}


def evaluate_variant(products, token_sets, name, brands=None):
    """Average LSH metrics over bootstraps for one representation."""
    sig = minhash_signatures(token_sets, k=K, seed=0)   # once for all products
    rows = []
    for boot, (train, test) in enumerate(bootstrap_splits(len(products), n_boot=N_BOOT)):
        gold = true_duplicate_pairs(products, test)
        sig_test = sig[:, test]
        for b, r, t in band_configs(K):
            if r > MAX_R:
                continue
            cand = lsh_candidates(sig_test, b, r, index=test)
            if brands is not None:
                cand = brand_filter(cand, brands)
            m = evaluate_candidates(cand, gold, n_products=len(test))
            rows.append({"variant": name, "bootstrap": boot, "b": b, "r": r, "t": t, **m})
    return pd.DataFrame(rows)


def main():
    products = load_products(HERE / "TVs-all-merged.json")
    brand_list = build_brand_list(products)
    attrs = [extract_attributes(p, brand_list) for p in products]
    brands = [a["brand"] for a in attrs]

    mw = [title_model_words(p["title"]) for p in products]
    mw_attr = [m | attribute_tokens(a) for m, a in zip(mw, attrs)]
    mw_attr_cut = drop_common_tokens(mw_attr, MAX_SHARE)
    
    df = pd.concat([
        evaluate_variant(products, mw, "1. title MW"),
        evaluate_variant(products, mw_attr, "2. + attribute tokens"),
        evaluate_variant(products, mw_attr_cut, "3. + frequency cut-off"),
        evaluate_variant(products, mw_attr_cut, "4. + brand blocking", brands=brands),
    ])
    df.to_csv(HERE / "lsh_results_per_bootstrap.csv", index=False)

    avg = (df.groupby(["variant", "b", "r", "t"], as_index=False)
             [["PQ", "PC", "F1_star", "frac_comparisons"]].mean()
             .sort_values(["variant", "frac_comparisons"]))
    print(avg.round(4).to_string(index=False))

    plot(avg, HERE / "lsh_ablation.png")


def add_literature(ax, metric):
    """Results reported in earlier papers, drawn as dashed lines / markers.
    MSMP and MSMP+: read off Figs. 2, 3 and 5 of Hartveld et al. (2018).
    MSM: F1 0.525 with all pairs. APFA: Valstar et al. (2021).
    Indicative only: their preprocessing and counting of comparisons differ from ours."""
    lit = pd.read_csv(HERE / "literature_curves.csv")
    styles = {"MSMP": ("#8f8d87", "--"), "MSMP+": ("#3d3c39", "--")}
    for name, (col, ls) in styles.items():
        g = lit[(lit.method == name) & (lit.metric == metric)]
        if len(g):
            ax.plot(g.frac_comparisons, g.value, ls=ls, lw=1.5, color=col,
                    label=f"{name} (reported)")
    if metric == "F1":   # MSM compares all pairs
        ax.axhline(0.525, color="#3d3c39", ls=":", lw=1.5, label="MSM, all pairs (reported)")
        # APFA (Valstar et al., 2021): F1 0.746 with 55,149 of ~1.3M pairs compared
        apfa = lit[(lit.method == "APFA") & (lit.metric == "F1")]
        ax.scatter(apfa.frac_comparisons, apfa.value, marker="*", s=120, color="#3d3c39",
                   zorder=5, label="APFA (reported)")


def plot(avg, out):
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]   # fixed order per variant
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for metric, ax in zip(["PC", "PQ", "F1_star"], axes):
        for (name, g), col in zip(avg.groupby("variant", observed=True), colors):
            ax.plot(g["frac_comparisons"], g[metric], marker="o", ms=4, lw=2,
                    color=col, label=name)
        if metric in ("PC", "PQ"):
            add_literature(ax, metric)
        ax.set_xscale("log")   # the interesting points are all below 5%
        ax.set_xlabel("Fraction of comparisons (log scale)")
        ax.set_ylabel(metric.replace("_star", "*"))
        ax.grid(alpha=.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    print("saved", out)


if __name__ == "__main__":
    main()
