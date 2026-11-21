"""
lsh.py -- min-hashing and LSH (banding), implemented from scratch.

Follows LSH from Lecture 4 and Leskovec et al., Mining of Massive
Datasets, Ch. 3:
  1. turn each product's token set into a min-hash signature of length k;
  2. split the signature into b bands of r rows (k = b * r);
  3. products that agree on ALL r rows of at least ONE band become a
     candidate pair.
"""

from collections import defaultdict
from itertools import combinations

import numpy as np

# The hash functions h(x) = (a + b*x) mod PRIME then behave like random permutations.
PRIME = 2_147_483_647  # 2^31 - 1


def minhash_signatures(token_sets, k, seed=0):
    """Min-hash signature matrix of shape (k, n_products).

    token_sets : list of sets of strings, one per product.
    k          : signature length (number of hash functions).

    Instead of k explicit permutations of the vocabulary we use k random
    hash functions h_i(x) = (a_i + b_i * x) mod p, as in Hartveld et al.
    (2018). Entry (i, j) is the smallest h_i over the tokens of product j.
    P[ M(i, c) == M(i, d) ] = Jaccard similarity of products c and d.
    """
    # 1. map every token to an integer id (the row of the characteristic matrix)
    vocab = {}
    ids_per_product = []
    for tokens in token_sets:
        ids = [vocab.setdefault(t, len(vocab)) for t in sorted(tokens)]
        ids_per_product.append(np.array(ids, dtype=np.int64))

    # 2. draw the k hash functions
    rng = np.random.default_rng(seed)
    a = rng.integers(1, PRIME, size=k, dtype=np.int64)
    b = rng.integers(1, PRIME, size=k, dtype=np.int64)

    # 3. fill the signature matrix column by column
    n = len(token_sets)
    sig = np.full((k, n), np.iinfo(np.int64).max, dtype=np.int64)
    for j, ids in enumerate(ids_per_product):
        if len(ids) == 0:
            continue  # empty product: column stays at +inf, never matches
        # hashes[i, t] = h_i(token t);
        hashes = (a[:, None] + b[:, None] * ids[None, :]) % PRIME
        sig[:, j] = hashes.min(axis=1)
    return sig


def lsh_candidates(sig, b, r, index=None):
    """Candidate pairs from banding a sig
    nature matrix.

    sig   : signature matrix (k, n) with k >= b * r (extra rows are unused).
    b, r  : number of bands and rows per band.
    index : optional list mapping column j -> original product index, so the
            returned pairs use the same indices as the gold pairs.
    Returns a set of (i, j) with i < j.
    """
    assert b * r <= sig.shape[0], "need b * r <= signature length"
    n = sig.shape[1]
    index = np.arange(n) if index is None else np.asarray(index)

    candidates = set()
    for band in range(b):
        rows = sig[band * r:(band + 1) * r, :]
        buckets = defaultdict(list)
        for j in range(n):
            # the band's r values ARE the bucket key: "same bucket" means
            # "identical in this band" (lecture's simplifying assumption)
            buckets[rows[:, j].tobytes()].append(index[j])
        for members in buckets.values():
            if len(members) > 1:
                for i, j in combinations(sorted(members), 2):
                    candidates.add((i, j))
    return candidates


def band_configs(k):
    """All (b, r) with b * r == k, and the threshold t = (1/b)^(1/r).

    Small t (many bands, few rows) -> many candidates, high PC, low PQ.
    Large t (few bands, many rows) -> few candidates, low PC, high PQ.
    """
    configs = []
    for r in range(1, k + 1):
        if k % r == 0:
            b = k // r
            configs.append((b, r, (1 / b) ** (1 / r)))
    return sorted(configs, key=lambda c: c[2])