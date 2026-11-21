"""
run_lsh.py -- evaluate the LSH step over bootstraps and plot the trade-off.

For every bootstrap and every (b, r) with b * r = k, compute the candidate
pairs on the TEST set and their PQ, PC, F1* and fraction of comparisons.
Results are averaged over bootstraps and plotted against the fraction of
comparisons, as in van Dam et al. (2016) and Hartveld et al. (2018).

Usage:  python run_lsh.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from data_eval import (load_products, true_duplicate_pairs, bootstrap_splits,
                       evaluate_candidates)
from representation import title_model_words
from lsh import minhash_signatures, lsh_candidates, band_configs

HERE = Path(__file__).parent
K = 600          # signature length; 600 has many divisors -> many (b, r)
N_BOOT = 5       # brief asks for >= 5; raise for the final runs
MAX_R = 30       # beyond this almost no candidates are left


def run(representation, name):
    products = load_products(HERE / "TVs-all-merged.json")
    token_sets = [representation(p) for p in products]

    # Signatures depend only on each product's own tokens, so we can compute
    # them once for all products and slice out the test columns per bootstrap.
    sig = minhash_signatures(token_sets, k=K, seed=0)

    rows = []
    for boot, (train, test) in enumerate(bootstrap_splits(len(products), n_boot=N_BOOT)):
        gold = true_duplicate_pairs(products, test)
        sig_test = sig[:, test]
        for b, r, t in band_configs(K):
            if r > MAX_R:
                continue
            cand = lsh_candidates(sig_test, b, r, index=test)
            m = evaluate_candidates(cand, gold, n_products=len(test))
            rows.append({"representation": name, "bootstrap": boot,
                         "b": b, "r": r, "t": t, **m})

    df = pd.DataFrame(rows)
    avg = (df.groupby(["representation", "b", "r", "t"], as_index=False)
             [["PQ", "PC", "F1_star", "frac_comparisons"]].mean()
             .sort_values("frac_comparisons"))
    return df, avg


def plot(avg_list, out=HERE / "lsh_tradeoff.png"):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for metric, ax in zip(["PC", "PQ", "F1_star"], axes):
        for avg in avg_list:
            ax.plot(avg["frac_comparisons"], avg[metric], marker="o", ms=3,
                    label=avg["representation"].iloc[0])
        ax.set_xlabel("Fraction of comparisons")
        ax.set_ylabel(metric.replace("_star", "*"))
        ax.grid(alpha=.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    print("saved", out)


if __name__ == "__main__":
    # Baseline: title model words (MSMP-style). New representations get their
    # own run(...) call here, and all curves end up on the same plot.
    df, avg = run(lambda p: title_model_words(p["title"]), "title model words")
    df.to_csv(HERE / "lsh_results_per_bootstrap.csv", index=False)
    print(avg.round(4).to_string(index=False))
    plot([avg])
