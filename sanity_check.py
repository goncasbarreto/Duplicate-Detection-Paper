"""sanity_check.py -- sanity checks for the data and the representation code."""
from collections import Counter
from pathlib import Path

from data_eval import load_products, true_duplicate_pairs, bootstrap_splits

# Path relative to this file, so it works whatever folder you run it from
DATA = Path(__file__).parent / "TVs-all-merged.json"

products = load_products(DATA)
n = len(products)
print("products:", n)                                              # expect 1624
print("per shop:", Counter(p["shop"] for p in products))
print("unique modelIDs:", len({p["modelID"] for p in products}))   # expect 1262
print("true duplicate pairs:", len(true_duplicate_pairs(products, range(n))))  # expect 399

for b, (train, test) in enumerate(bootstrap_splits(n)):
    assert len(set(train) & set(test)) == 0          # no product in both sets
    assert len(train) + len(test) == n               # every product is in one set
    gold = true_duplicate_pairs(products, test)
    print(f"bootstrap {b}: train={len(train)}, test={len(test)}, "
          f"test duplicate pairs={len(gold)}")

from representation import title_model_words

tests = [
    # --- real titles: one TV sold by three shops ---
    ('LG - 55" Class / LED /1080p / 120Hz / 3D / Smart HDTV',
     {"1080p", "120hz", "3d", "55inch"}),
    ('LG 55" Class (54.6" Diag.) 1080p 120Hz LED-LCD HDTV 55LW5600',
     {"1080p", "120hz", "54.6inch", "55inch", "55lw5600"}),
    ("LG Infinia 55LW5600 55-Inch Cinema 3D 1080p 120 Hz LED-LCD HDTV with Smart TV "
     "and Four Pairs of 3D Glasses (2011 Model)",
     {"1080p", "120hz", "3d", "55inch", "55lw5600"}),
    # --- real titles: TheNerds, and a curly quote ” ---
    ("Optoma TH1060P DLP Projector - 1080p - 16:9 - TH1060P - LCD TVs - "
     "OPTOMA TECHNOLOGY LCD TVs - TheNerds.net",
     {"1080p", "th1060p"}),
    ("Newegg.com - Toshiba 65” 4K Ultra HD 240Hz Smart LED TV with 3D Blu-Ray "
     "Player and Soundbar – 65L9300UBDX6400KIT",
     {"240hz", "3d", "4k", "65inch", "65l9300ubdx6400kit"}),
    # --- made-up edge cases ---
    ("Samsung 46 inches 240 Hertz LED TV UN46F6400",
     {"240hz", "46inch", "un46f6400"}),
    ("Sony 40'' Class 1080p LCD HDTV, KDL-40EX640",
     {"1080p", "40inch", "kdl-40ex640"}),
    ("Vizio E-Series 32-inch 60Hz 720p (2014 Model) [E320-B2]",
     {"32inch", "60hz", "720p", "e320-b2"}),
    ("Panasonic VIERA 50 Plasma TV 600 Hz",
     {"600hz"}),
]

for title, expected in tests:
    got = title_model_words(title)
    status = "OK  " if got == expected else "FAIL"
    print(status, title[:60])
    if got != expected:
        print("     got:     ", sorted(got))
        print("     expected:", sorted(expected))