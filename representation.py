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
    """Lower-case and normalise inch / hz units."""
    text = text.lower()
    text = re.sub(r"(\d)\s*" + INCH_VARIANTS, r"\1inch", text)
    text = re.sub(r"(\d)\s*" + HZ_VARIANTS, r"\1hz", text)
    # Brackets, slashes and similar punctuation become spaces. Otherwise the
    # regex glues them to tokens ("(54", "/1080p") and splits decimals
    # ("(54.6inch" -> "(54" + ".6inch"). Dots and hyphens inside words stay.
    text = re.sub(r"[()\[\]{}/\\|,;:–—]", " ", text)
    return text


def title_model_words(title):
    """Set of model words in a (cleaned) product title."""
    cleaned = clean_text(title)
    # group(0) = the full match; findall would return the inner groups instead
    return {m.group(0) for m in MW_REGEX.finditer(cleaned)}


if __name__ == "__main__":
    examples = [
        'Sharp 70" 1080p 120Hz LED-LCD HDTV - LC70LE650U',
    ]
    for t in examples:
        print(t, "->", title_model_words(t))
    