"""Small, dependency-free text helpers shared by indexing, search and verification."""
import re

STOP = frozenset(
    "a an and are as at be been but by can could did do does for from had has have how i if in into is it its may more most "
    "not of on or our should so such than that the their them then there these they this those to was we were what when where "
    "which who why will with would you your about between each other some any also".split()
)


def stem(w: str) -> str:
    """A light stemmer: enough to match 'risks' with 'risk' and 'poisoning' with 'poison'."""
    for end in ("ingly", "ing", "edly", "ies", "ed", "es", "s"):
        if w.endswith(end) and len(w) - len(end) >= 4:
            return w[: -len(end)] + ("y" if end == "ies" else "")
    return w


def tokens(text: str) -> list[str]:
    return [stem(w) for w in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower()) if w not in STOP]


# a full stop after one of these does not end a sentence
_ABBR = "".join(rf"(?<!\b{a}\.)" for a in (r"e\.g", r"i\.e", "et al", "etc", "cf", "vs", "Fig", "Figs", "Sec", "Secs", "No", "Dr", "Mr", r"U\.S", "App", "Eq"))


def sentences(text: str) -> list[str]:
    parts = re.split(r"\s*[•▪●◦]\s*|" + _ABBR + r"(?<=[.!?])[\"”)]?\s+(?=[A-Z“\"(\[0-9])", text)
    return [s.strip() for s in parts if s and s.strip()]


WORDS = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}


def numbers(text: str) -> set[str]:
    """Numbers in digits or words, ignoring reference marks like [12]. 'One' is skipped: it is usually a pronoun."""
    text = re.sub(r"\[\d+(?:,\s*\d+)*\]", "", text.lower())
    return set(re.findall(r"\d+(?:[.,]\d+)*", text)) | {WORDS[w] for w in re.findall(r"[a-z]+", text) if w in WORDS and w != "one"}
