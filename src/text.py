"""Text cleaning and tokenization shared by the lexical retrievers."""
import html
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

VIDEO_RE = re.compile(r"\[\[VIDEOID:[^\]]*\]\]", re.I)
ASIN_RE = re.compile(r"\[\[ASIN:\S*\s?([^\]]*)\]\]", re.I)  # keep the linked product name, drop the id
TAG_RE = re.compile(r"<[^>]+>")
TOKEN_RE = re.compile(r"[a-z0-9]+")
STOP_WORDS = frozenset(ENGLISH_STOP_WORDS)
FIELDS = ("title", "store", "features", "description")


def clean(s: str) -> str:
    """Remove HTML tags and Amazon media markup, unescape HTML entities."""
    s = VIDEO_RE.sub(" ", s)
    s = ASIN_RE.sub(r" \1 ", s)
    s = TAG_RE.sub(" ", s)
    return html.unescape(s)


def tokenize(s: str) -> list:
    """Lowercased alphanumeric tokens without English stop words."""
    return [t for t in TOKEN_RE.findall(clean(s or "").lower()) if t not in STOP_WORDS]
