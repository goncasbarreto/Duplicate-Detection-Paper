# Duplicate Detection of TV Products with LSH

Code for the paper on finding duplicate TV listings across four web shops
(Amazon, Best Buy, Newegg, TheNerds). Min-hashing and LSH are implemented
from scratch. LSH picks candidate pairs, and a classifier then decides which
candidate pairs are duplicates.

## Packages needed
- `numpy`, `pandas`, `matplotlib`, `scikit-learn`

```
pip install numpy pandas matplotlib scikit-learn
```

- In the same folder as the code:
  - `TVs-all-merged.json` (the data set: 1,624 products)
  - `literature_curves.csv` (published results from earlier papers, used in the plots)

## How to run

Run the two scripts from the folder with the code:

```
python run_lsh.py        # step 1: the LSH experiments
python classifier.py     # step 2: the full method (LSH + classifier)
```

Each script prints a table with the average results over the bootstraps and
saves its plot.

| Script | Output files |
|---|---|
| `run_lsh.py` | `lsh_results_per_bootstrap.csv`, `lsh_ablation.png` |
| `classifier.py` | `classifier_results_per_bootstrap.csv`, `f1_vs_fraction.png` |

## The files

| File | What it does |
|---|---|
| `data_eval.py` | Loads the data, makes the bootstrap train/test splits, and computes the metrics (PQ, PC, F1*, F1, fraction of comparisons). |
| `representation.py` | Cleans titles (units like inch and Hz) and takes the model words from each title. Removes tokens that occur in too many products. |
| `attributes.py` | The conversion table: maps the different key names of each shop to one standard attribute (brand, size, resolution, ...), cleans the values, and compares two products per attribute. |
| `lsh.py` | Min-hash signatures and LSH banding. |
| `run_lsh.py` | Step 1: compares four versions of the LSH input (title model words, + attribute tokens, + frequency cut-off, + brand blocking). |
| `classifier.py` | Step 2: computes similarity features for every LSH candidate pair, trains a classifier (logistic regression and gradient boosting), and optionally clusters the predictions so that one cluster never has two listings from the same shop. |

## How the method works

1. Every product becomes a set of tokens: model words from its title plus
   attribute tokens such as `brand=lg` and `size=55`.
2. Tokens that appear in more than 30% of products are dropped.
3. Min-hashing turns each set into a signature of 600 numbers. LSH splits the
   signature into `b` bands of `r` rows. Two products that are equal in at
   least one band become a candidate pair.
4. Candidate pairs with two different known brands are dropped (brand blocking).
5. For each remaining pair, the classifier gets similarity features (title
   similarity, model-word similarity, attribute agreement) and predicts
   duplicate or not.

## Evaluation

- 20 bootstraps. In each one, about 63% of the products are used for training
  and the rest for testing.
- All results are computed on the test products only.
- The `modelID` field is used only to know the true duplicates for training
  and evaluation. The method itself never reads it.
- Duplicates that LSH does not propose count as missed (false negatives).

## Settings you can change

| Setting | File | Default | Meaning |
|---|---|---|---|
| `N_BOOT` | `run_lsh.py`, `classifier.py` | 20 | Number of bootstraps |
| `K` | `run_lsh.py` | 600 | Length of the min-hash signature |
| `MAX_SHARE` | `run_lsh.py` | 0.30 | Drop tokens found in more than this share of products |
| `CONFIGS` | `classifier.py` | 7 pairs | The `(b, r)` combinations tried by the classifier |