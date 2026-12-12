"""Cleaning, anonymisation, tokenisation, stop-word removal and lemmatisation."""
from __future__ import annotations

import html
import re
import unicodedata
from functools import lru_cache

from spacy.lang.en.stop_words import STOP_WORDS

# Words that appear in almost every resume / job ad and carry no signal.
DOMAIN_STOPWORDS = {
    "resume", "cv", "curriculum", "vitae", "objective", "summary", "profile",
    "experience", "experienced", "responsibility", "responsibilities", "responsible",
    "work", "worked", "working", "company", "client", "year", "years", "month",
    "months", "skill", "skills", "detail", "details", "knowledge", "good",
    "strong", "excellent", "ability", "able", "use", "using", "used", "include",
    "including", "etc", "role", "job", "candidate", "requirement", "requirements",
    "description", "team", "project", "projects", "pvt", "ltd", "present",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "jan", "feb", "mar", "apr",
    "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
}
STOPWORDS = {w.lower() for w in STOP_WORDS} | DOMAIN_STOPWORDS

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_URL = re.compile(r"(https?://\S+|www\.\S+|linkedin\.com/\S+|github\.com/\S+)", re.I)
_PHONE = re.compile(r"(?<!\w)(\+?\d[\d\s().-]{7,}\d)(?!\w)")
# Lines that carry protected / sensitive attributes. They are removed before
# scoring so that gender, age, religion, etc. can never influence the match.
_SENSITIVE_LINE = re.compile(
    r"^\s*(date of birth|d\.?o\.?b|birth ?date|age|gender|sex|marital status|"
    r"religion|nationality|father'?s name|husband'?s name|cnic|national id|"
    r"passport( no)?|domicile|blood group)\b.*$",
    re.I | re.M,
)
_BULLETS = re.compile(r"[•‣◦⁃∙▪●■➢✓✔]")
_HTML_TAG = re.compile(r"<[^>]+>")


_MOJIBAKE = re.compile(r"[ÃÂâ][\u0080-¿€™œ\u009d‚-„†-…‰‹›]")


def fix_mojibake(text: str) -> str:
    """Repair UTF-8 text that was decoded as Latin-1/CP1252 ("NaÃ¯ve" -> "Naïve").

    Common in scraped datasets such as the Kaggle resume CSVs.
    """
    if not _MOJIBAKE.search(text):
        return text
    for codec in ("cp1252", "latin-1"):
        try:
            return text.encode(codec).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
    # Mixed text: repair word by word
    def _fix(m):
        word = m.group(0)
        for codec in ("cp1252", "latin-1"):
            try:
                return word.encode(codec).decode("utf-8")
            except (UnicodeEncodeError, UnicodeDecodeError):
                continue
        return word
    return re.sub(r"\S*[ÃÂâ]\S*", _fix, text)


def normalize_text(text: str) -> str:
    """Repair encoding, unicode-normalise, strip HTML, unify bullets and whitespace."""
    if not text:
        return ""
    text = fix_mojibake(text)
    text = unicodedata.normalize("NFKC", text)
    if "<" in text and ">" in text:
        text = html.unescape(_HTML_TAG.sub(" ", text))
    text = _BULLETS.sub("\n", text)
    text = text.replace(" ", " ")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # words split across lines
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def anonymize(text: str) -> str:
    """Remove contact details and sensitive attribute lines (ethics section)."""
    text = _SENSITIVE_LINE.sub(" ", text)
    text = _EMAIL.sub(" ", text)
    text = _URL.sub(" ", text)
    text = _PHONE.sub(" ", text)
    return text


@lru_cache(maxsize=1)
def _lemma_table():
    """spaCy's English lookup lemmatiser table (works offline, no model needed)."""
    try:
        from spacy.lookups import load_lookups

        return load_lookups("en", ["lemma_lookup"]).get_table("lemma_lookup")
    except Exception:  # spacy-lookups-data not installed
        return None


def lemmatize(word: str) -> str:
    table = _lemma_table()
    if table is None:
        return word
    return table.get(word, word)


def is_content_token(text: str) -> bool:
    if text in STOPWORDS or len(text) < 2:
        return False
    if not any(ch.isalpha() for ch in text):  # numbers, dates, punctuation
        return False
    return True


_SIMPLE_TOKEN = re.compile(r"[a-z][a-z0-9+#.]*[a-z0-9+#]|[a-z]")


def simple_tokens(text: str) -> list[str]:
    """Plain lower-case tokens with stop-words removed (no synonyms, no lemmas).

    Used by the keyword baseline so that the comparison with the AI approach is fair.
    """
    return [t for t in _SIMPLE_TOKEN.findall(text.lower()) if is_content_token(t)]
