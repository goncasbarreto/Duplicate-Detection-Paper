"""
attributes.py: the conversion table. Maps each shop's key names to one
standard attribute, cleans the values, and falls back on the title when a
shop does not give the attribute.

Standard attributes: brand, size, refresh, resolution, panel, width, height,
depth, weight, power, contrast, hdmi, usb, component, composite, pc_input,
3d, smart.
A value is None when it cannot be found. The method treats None as neutral
(no evidence for or against a duplicate).
"""

import re

from representation import clean_text

# ---------------------------------------------------------------------------
# 1. Conversion table: standard attribute -> the key names used by the shops
#    (TheNerds keys end in ":"; that is stripped before the lookup)
# ---------------------------------------------------------------------------
CONVERSION_TABLE = {
    "brand": ["Brand",                    # Newegg, Best Buy
              "Brand Name"],              # Amazon, TheNerds
    "size": ["Screen Size Class",         # Best Buy (marketed size, not the measured diagonal)
             "Screen Size",               # Newegg, TheNerds
             "Display Size"],             # Amazon
    "refresh": ["Screen Refresh Rate",    # Best Buy
                "Refresh Rate",           # Newegg
                "Standard Refresh Rate"], # TheNerds (not the "Enhanced" one)
    "resolution": ["Vertical Resolution", # Best Buy: "1080p"
                   "Maximum Resolution",  # Best Buy, Newegg, TheNerds: "1920 x 1080"
                   "Native Resolution"],
    "panel": ["TV Type",                  # Best Buy: "LED Flat-Panel"
              "Display Technology",       # Amazon: "LED-lit", "Plasma"
              "Display Type"],
    # --- extension: numeric attributes, compared with a tolerance -------------
    "width": ["Product Width",            # Best Buy: '44-7/8"'
              "Width",                    # Best Buy, TheNerds
              "Dimensions Without Stand"],  # Newegg: 'W x H x D' (first number)
    "height": ["Product Height (without stand)",  # Best Buy
               "Dimensions Without Stand"],       # Newegg (second number)
    "depth": ["Product Depth (without stand)",    # Best Buy
              "Dimensions Without Stand"],        # Newegg (third number)
    "weight": ["Weight", "Product Weight",        # Best Buy: '83.1 lbs. with stand (76.1 lbs. without)'
               "Weight Without Stand", "Weight With Stand"],  # Newegg: one value each
    "power": ["Power Consumption (watts) Power On",  # Best Buy
              "Power Consumption"],                  # Newegg: 'Typical Power Consumption: 60 W'
    "contrast": ["Dynamic Contrast Ratio"],  # Best Buy, Newegg, TheNerds: "5,000,000:1"
    # --- extension: connections and features (counts or yes-no) --------------
    "hdmi": ["HDMI Inputs", "HDMI"],
    "usb": ["USB Port", "USB Input", "USB"],              # yes/no (Best Buy) or a count (Newegg)
    "component": ["Component Video Inputs", "Component Video"],
    "composite": ["Composite Inputs", "Composite A/V"],
    "pc_input": ["PC Inputs", "PC Input"],
    "3d": ["3D-Ready", "3DTV"],
    "smart": ["Smart Capable", "Smart TV"],
}

# Numeric attributes compared with a tolerance instead of exactly, because shops
# round and convert differently.
# The allowed difference is set from the data by fit_tolerances(), following
# APFA (Valstar et al., 2021): min(1, half the standard deviation).
TOLERANT = ("width", "height", "depth", "weight", "power")
ALLOWED_DIFFERENCE = {}


def fit_tolerances(all_attrs):
    """Set the allowed difference for each numeric attribute in ALLOWED_DIFFERENCE.

    The allowed difference is half the attribute's standard deviation, at most 1.
    all_attrs: list of attribute dicts, one per product (no labels used)
    Returns: dict attribute -> allowed difference
    """
    import numpy as np
    for name in TOLERANT:
        values = [x for a in all_attrs if a[name] is not None
                  for x in (a[name] if isinstance(a[name], tuple) else (a[name],))]
        ALLOWED_DIFFERENCE[name] = min(1.0, float(np.std(values)) / 2)
    return ALLOWED_DIFFERENCE

# ---------------------------------------------------------------------------
# 2. Brands
# ---------------------------------------------------------------------------
# Variants of one brand name -> the standard name
BRAND_ALIASES = {
    "lg electronics": "lg",
    "samsung electronics": "samsung",
    "sceptre inc.": "sceptre",
    "sceptre inc": "sceptre",
}
# Best Buy house brands: never in the key-value pairs, only in titles
EXTRA_BRANDS = {"insignia", "dynex", "tcl", "avue", "venturer"}


def build_brand_list(products):
    """All brand names found in the key-value pairs, plus EXTRA_BRANDS.

    Uses only the product descriptions, never the modelID, so building it on
    all products leaks no gold labels.
    """
    brands = set(EXTRA_BRANDS)
    for p in products:
        b = _lookup(p, "brand")
        if b:
            brands.add(_norm_brand(b))
    return brands


def _norm_brand(value):
    """Lower-case a brand name and map variants to one name.

    Example: 'LG Electronics' -> 'lg'
    """
    v = value.strip().lower()
    return BRAND_ALIASES.get(v, v)


def _brand_from_title(title, brands):
    """First known brand name that appears as a whole word in the title.
    Longest names first, so "lg electronics" beats "lg"."""
    t = title.lower()
    for b in sorted(brands, key=len, reverse=True):
        if re.search(r"(^|[^a-z])" + re.escape(b) + r"([^a-z]|$)", t):
            return BRAND_ALIASES.get(b, b)
    return None


# ---------------------------------------------------------------------------
# 3. Value cleaning per attribute
# ---------------------------------------------------------------------------
def _lookup(product, attribute):
    """Raw value of an attribute: the first key from the conversion table
    that the product has, or None."""
    feats = {k.rstrip(":").strip(): v for k, v in product["features"].items()}
    for key in CONVERSION_TABLE[attribute]:
        if key in feats:
            return feats[key]
    return None


def _lookup_all(product, attribute):
    """All raw values of an attribute (some keys give several, e.g. weight)."""
    feats = {k.rstrip(":").strip(): v for k, v in product["features"].items()}
    return [feats[k] for k in CONVERSION_TABLE[attribute] if k in feats]


def _clean_size(text):
    """'55"', '55 inches', '32" Class (31.5" Diag.)' -> 55 / 32 (whole inches).
    Takes the FIRST number, which is the marketed class size."""
    m = re.search(r"(\d+(?:\.\d+)?)", clean_text(text))
    if not m:
        return None
    x = float(m.group(1))
    return int(round(x)) if 10 <= x <= 110 else None   # reject nonsense values


def _clean_refresh(text):
    """'120Hz', 'TruMotion 120hz', 'Clear Motion Rate 120', '60 Hz' -> 120 / 60."""
    m = re.search(r"(\d+)", clean_text(text))
    return int(m.group(1)) if m else None


RESOLUTION_PATTERNS = [          # checked in this order
    (r"3840x2160|3480x2160|2160p|4k|ultrahd", "2160p"),
    (r"1920x1080|1080p", "1080p"),
    (r"1080i", "1080i"),
    (r"1366x768|1365x768|1280x720|1024x768|720p", "720p"),
    (r"480p|480i", "480p"),
]


def _clean_resolution(text):
    """Resolution as one label: '2160p', '1080p', '1080i', '720p', '480p', or None.

    Example: '1920 x 1080' -> '1080p', 'Full HD 1080p' -> '1080p'
    ('3480x2160' is a typo in the data, kept on purpose.)
    """
    s = text.lower().replace(" ", "")
    for pattern, label in RESOLUTION_PATTERNS:
        if re.search(pattern, s):
            return label
    return None


def _clean_panel(text):
    """Panel technology: 'oled', 'plasma' or 'lcd'. An "LED TV" is an LCD
    with LED backlight, and shops label the same TV both ways, so LED and
    LCD are merged into 'lcd'."""
    s = text.lower()
    if "oled" in s:          # check before "led"
        return "oled"
    if "plasma" in s:
        return "plasma"
    if "led" in s or "lcd" in s:
        return "lcd"
    return None


def _first_number(text):
    """First number in a text, with commas removed. None if there is no number.

    Example: '5,000,000:1' -> 5000000.0
    """
    m = re.search(r"(\d+(?:[.,]\d+)*)", text or "")
    return float(m.group(1).replace(",", "")) if m else None


def _inches(text):
    """All lengths in a text, in inches. Handles Best Buy fractions
    ('44-7/8"' -> 44.875) and decimals ('41.7"')."""
    out = []
    for whole, num, den, dec in re.findall(r"(\d+)(?:-(\d+)/(\d+)|(\.\d+))?", text):
        x = float(whole) + (int(num) / int(den) if num else float(dec or 0))
        out.append(x)
    return out


def _clean_dimension(raw, key_index):
    """Width / height / depth in inches. For Newegg's 'W x H x D' strings,
    key_index says which of the three numbers to take."""
    xs = _inches(raw.split(";")[0])
    if "inches" in raw.lower():          # Amazon: the order of W, H and D varies,
        if key_index != 0 or not xs:     # but the width is always the largest
            return None
        xs = [max(xs[:3])]
    elif " x " in raw.lower():
        xs = xs[key_index:key_index + 1]
    return round(xs[0], 2) if xs and 0.5 <= xs[0] <= 100 else None


def _clean_weights(raws):
    """Every weight mentioned (with and without stand), in pounds.
    Shops differ in which one they give, so all are kept and compared."""
    ws = set()
    for raw in raws:
        for x in re.findall(r"(\d+(?:\.\d+)?)\s*(?:lbs?|pounds)", raw.lower()):
            ws.add(float(x))
    return tuple(sorted(ws)) or None


def _clean_power(text):
    """Power use when on, in watts; standby values are ignored."""
    t = text.lower()
    if "standby" in t and not re.search(r"\b(on|typical)\b", t):
        return None
    m = re.search(r"(\d+(?:\.\d+)?)\s*w", t) or re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*", t)
    x = float(m.group(1)) if m else None
    return x if x and x >= 10 else None


def _clean_contrast(text):
    """Dynamic contrast ratio as a whole number.

    Example: '5,000,000:1' -> 5000000
    """
    x = _first_number(text)
    return int(x) if x else None


def _clean_count(text):
    """Number of ports: 'Yes' -> None (present, count unknown), 'No'/'0' -> 0,
    '2 In', '1 (Side)', '2' -> the number."""
    t = text.strip().lower()
    if t.startswith("no") or t == "0":
        return 0
    x = _first_number(t)
    return int(x) if x is not None and x < 10 else None


def _clean_yes_no(text):
    """True if present, False if absent, None if unclear."""
    t = text.strip().lower()
    if t.startswith("no"):
        return False
    if t.startswith("unknown") or t.startswith("not"):
        return None
    return True


# ---------------------------------------------------------------------------
# 4. Public functions
# ---------------------------------------------------------------------------
def extract_attributes(product, brands):
    """Standard attributes of one product: key-value pairs first, title as fallback.

    product: one product from load_products
    brands: set of known brand names (from build_brand_list)
    Returns: dict with one value per attribute, e.g. {'brand': 'lg', 'size': 55, ...};
             None when the attribute is not found
    """
    title = product["title"]
    ctitle = clean_text(title)

    brand = _lookup(product, "brand")
    brand = _norm_brand(brand) if brand else _brand_from_title(title, brands)

    raw = _lookup(product, "size")
    size = _clean_size(raw) if raw else None
    if size is None:
        m = re.search(r"(\d+(?:\.\d+)?)inch", ctitle)
        size = _clean_size(m.group(1)) if m else None

    raw = _lookup(product, "refresh")
    refresh = _clean_refresh(raw) if raw else None
    if refresh is None:
        m = re.search(r"(\d+)hz", ctitle)
        refresh = int(m.group(1)) if m else None

    raw = _lookup(product, "resolution")
    resolution = (_clean_resolution(raw) if raw else None) or _clean_resolution(title)

    raw = _lookup(product, "panel")
    panel = (_clean_panel(raw) if raw else None) or _clean_panel(title)

    dims = {}
    for i, name in enumerate(["width", "height", "depth"]):
        raw = _lookup(product, name)
        dims[name] = _clean_dimension(raw, i) if raw else None

    weight = _clean_weights(_lookup_all(product, "weight"))
    raw = _lookup(product, "power")
    power = _clean_power(raw) if raw else None
    raw = _lookup(product, "contrast")
    contrast = _clean_contrast(raw) if raw else None

    counts = {}
    for name in ("hdmi", "component", "composite", "pc_input"):
        raw = _lookup(product, name)
        counts[name] = _clean_count(raw) if raw else None
    flags = {}
    for name in ("usb", "3d", "smart"):
        raw = _lookup(product, name)
        flags[name] = _clean_yes_no(raw) if raw else None

    return {"brand": brand, "size": size, "refresh": refresh,
            "resolution": resolution, "panel": panel, **dims,
            "weight": weight, "power": power, "contrast": contrast, **counts, **flags}


def compare(attribute, a, b):
    """+1 if the values agree, -1 if they conflict, 0 if either is unknown
    (missing = neutral). Numeric attributes may differ by ALLOWED_DIFFERENCE
    (call fit_tolerances() first)."""
    if a is None or b is None:
        return 0
    if attribute in TOLERANT:
        allowed = ALLOWED_DIFFERENCE[attribute]
        xs = a if isinstance(a, tuple) else (a,)    # weight: several values;
        ys = b if isinstance(b, tuple) else (b,)    # agree if any pair is close
        return 1 if any(abs(x - y) <= allowed for x in xs for y in ys) else -1
    return 1 if a == b else -1


# Only exact, reliable attributes become LSH tokens. Refresh rate is unreliable
# across shops; width/contrast/HDMI need tolerance or are too sparse, so those
# are used in the classifier only (see compare()).
TOKEN_ATTRIBUTES = ("brand", "size", "resolution", "panel")


def attribute_tokens(attrs):
    """Attributes as tokens for min-hashing, e.g. {'brand=lg', 'size=55'}.
    Unknown attributes give no token."""
    return {f"{k}={attrs[k]}" for k in TOKEN_ATTRIBUTES if attrs[k] is not None}