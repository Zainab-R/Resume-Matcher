"""Vector representations: TF-IDF (baseline) and Sentence-BERT (semantic)."""
from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

log = logging.getLogger(__name__)

DEFAULT_SBERT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TERM_IDF_FILE = Path(__file__).parent / "data" / "term_idf.json"


@lru_cache(maxsize=1)
def load_term_idf() -> tuple[dict[str, float], float] | None:
    """IDF learned once from a reference resume corpus (scripts/build_idf.py).

    Using a fixed IDF makes scores comparable whether you match one resume or
    rank a thousand: the result no longer depends on who else is in the pool.
    """
    try:
        data = json.loads(TERM_IDF_FILE.read_text(encoding="utf-8"))
        return data["idf"], float(data["default"])
    except (OSError, ValueError, KeyError):
        return None


def _weighted(tokens: str, idf: dict[str, float], default: float) -> dict[str, float]:
    counts = Counter(tokens.split())
    vec = {t: (1.0 + math.log(c)) * idf.get(t, default) for t, c in counts.items()}
    norm = math.sqrt(sum(v * v for v in vec.values()))
    return {t: v / norm for t, v in vec.items()} if norm else {}


def fixed_idf_similarity(queries: list[str], docs: list[str], idf: dict[str, float], default: float) -> np.ndarray:
    """Cosine similarity of sublinear-TF x fixed-IDF unigram vectors."""
    qv = [_weighted(q, idf, default) for q in queries]
    dv = [_weighted(d, idf, default) for d in docs]
    out = np.zeros((len(qv), len(dv)))
    for i, q in enumerate(qv):
        for j, d in enumerate(dv):
            small, big = (q, d) if len(q) < len(d) else (d, q)
            out[i, j] = sum(v * big.get(t, 0.0) for t, v in small.items())
    return out


def tfidf_similarity(queries: list[str], docs: list[str], background: list[str] | None = None) -> np.ndarray:
    """Cosine similarity matrix (len(queries) x len(docs)) between pre-tokenised texts.

    Texts must already be space-joined tokens (see ``SkillExtractor.normalized_tokens``
    or ``preprocess.simple_tokens``). IDF is learned on docs + queries + optional
    background corpus.
    """
    corpus = list(docs) + list(queries) + list(background or [])
    vectorizer = TfidfVectorizer(
        token_pattern=r"(?u)\S+", lowercase=False, ngram_range=(1, 2),
        sublinear_tf=True, min_df=1, norm="l2",
    )
    vectorizer.fit(corpus)
    q = vectorizer.transform(queries)
    d = vectorizer.transform(docs)
    return (q @ d.T).toarray()


class SbertEncoder:
    """Sentence-BERT encoder (Reimers & Gurevych, 2019).

    Long resumes exceed the model's 256-token window, so the text is split into
    ~120-word chunks; the document vector is the normalised mean of its chunk
    embeddings.
    """

    def __init__(self, model_name: str = DEFAULT_SBERT_MODEL, chunk_words: int = 120, device: str | None = None):
        from sentence_transformers import SentenceTransformer  # heavy import, done lazily

        self.model_name = model_name
        self.chunk_words = chunk_words
        self.model = SentenceTransformer(model_name, device=device)

    def _chunks(self, text: str) -> list[str]:
        words = re.split(r"\s+", text.strip())
        if not words or words == [""]:
            return [""]
        size = self.chunk_words
        step = max(1, size - 20)  # 20-word overlap keeps context across boundaries
        return [" ".join(words[i:i + size]) for i in range(0, max(1, len(words) - 20), step)]

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        all_chunks, owners = [], []
        for idx, text in enumerate(texts):
            for chunk in self._chunks(text):
                all_chunks.append(chunk)
                owners.append(idx)
        emb = self.model.encode(all_chunks, batch_size=batch_size, normalize_embeddings=True,
                                show_progress_bar=False, convert_to_numpy=True)
        owners = np.asarray(owners)
        out = np.zeros((len(texts), emb.shape[1]), dtype=np.float32)
        for idx in range(len(texts)):
            vec = emb[owners == idx].mean(axis=0)
            norm = np.linalg.norm(vec)
            out[idx] = vec / norm if norm else vec
        return out

    def similarity(self, queries: list[str], docs: list[str]) -> np.ndarray:
        q = self.encode(queries)
        d = self.encode(docs)
        return q @ d.T


@lru_cache(maxsize=4)
def load_sbert(model_name: str = DEFAULT_SBERT_MODEL) -> SbertEncoder | None:
    """Return a cached SBERT encoder, or None if the library/model is unavailable.

    The first call downloads the model (~90 MB) from Hugging Face.
    """
    try:
        return SbertEncoder(model_name)
    except Exception as exc:  # ImportError, no internet, ...
        log.warning("Sentence-BERT unavailable (%s); falling back to TF-IDF only.", exc)
        return None
