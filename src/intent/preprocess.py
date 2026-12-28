"""Text cleaning shared by training, evaluation and the API."""
import re
import unicodedata

_URL = re.compile(r"https?://\S+|www\.\S+")
_ELONGATED = re.compile(r"([^\W\d_])\1{2,}")   # "plzzzz" -> "plzz"; digits are kept
_REPEAT_PUNCT = re.compile(r"([?!.,।])\1+")
_SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text))
    text = text.replace("\u200c", "").replace("\u200d", "")
    text = _URL.sub(" <url> ", text).lower()
    text = _ELONGATED.sub(r"\1\1", text)
    text = _REPEAT_PUNCT.sub(r"\1", text)
    return _SPACES.sub(" ", text).strip()


def tokenize(text: str) -> list[str]:
    """Whitespace tokens with punctuation removed.

    Regex \\w splits Bangla words at vowel signs, so Unicode categories are used.
    """
    cleaned = "".join(
        " " if unicodedata.category(ch).startswith("P") else ch for ch in normalize(text)
    )
    return cleaned.split()
