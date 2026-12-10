"""
representation.py -- turn a product into a set of tokens for min-hashing.

Baseline: model words from the title, as in MSMP (van Dam et al., 2016),
after the unit cleaning of MSMP+ (Hartveld et al., 2018).
"""

import re

# Model word regex from van Dam et al. (2016): a token that mixes digits with
# non-digits (e.g. "1080p", "120hz", "lc70le650u").
MW_REGEX = re.compile(
    r"[a-zA-Z0-9]*(([0-9]+[^0-9, ]+)|([^0-9, ]+[0-9]+))[a-zA-Z0-9]*"
)

# Unit cleaning (Hartveld et al., 2018): map the variants of the two most
# frequent units to one form and glue them to the number before them,
# so that 70", 70 inch, 70-Inch and 70 inches all become "70inch".
INCH_VARIANTS = r'(?:"|”|\'\'|-?\s*inches|-?\s*inch)'
HZ_VARIANTS = r"(?:-?\s*hertz|-?\s*hz)"


def clean_text(text):
    """Lower-case a text, write units in one form and remove punctuation.

    text: a title or a feature value
    Returns: the cleaned text
    Example: 'Samsung 55" 120 Hz LED' -> 'samsung 55inch 120hz led'
    """
    text = text.lower()
    text = re.sub(r"(\d)\s*" + INCH_VARIANTS, r"\1inch", text)
    text = re.sub(r"(\d)\s*" + HZ_VARIANTS, r"\1hz", text)
    # Brackets, slashes and similar punctuation become spaces. Otherwise the
    # regex glues them to tokens ("(54", "/1080p") and splits decimals
    # ("(54.6inch" -> "(54" + ".6inch"). Dots and hyphens inside words stay.
    text = re.sub(r"[()\[\]{}/\\|,;:–—]", " ", text)
    return text


def title_model_words(title):
    """Words in the title that mix letters and digits.

    title: the product title
    Returns: a set of model words
    Example: 'LG 47" 1080p LED TV 47LM6700' -> {'47inch', '1080p', '47lm6700'}
    """
    cleaned = clean_text(title)
    # group(0) = the full match; findall would return the inner groups instead
    return {m.group(0) for m in MW_REGEX.finditer(cleaned)}


def drop_common_tokens(token_sets, max_share=0.30):
    """Remove tokens that occur in more than `max_share` of all products.

    Tokens such as "1080p" or "panel=lcd" occur in most TVs, so they put many 
    different products in the same LSH bucket without helping to tell duplicates 
    apart. Uses only token counts, never the gold labels. A product that would 
    lose all its tokens keeps its original set.
    """
    from collections import Counter
    n = len(token_sets)
    df = Counter(t for tokens in token_sets for t in tokens)   # document frequency
    return [{t for t in tokens if df[t] / n <= max_share} or tokens
            for tokens in token_sets]

    