"""Plain keyword-matching baselines the AI approach is compared against (objective 3)."""
from __future__ import annotations

import numpy as np

from .encoders import tfidf_similarity
from .preprocess import normalize_text, simple_tokens


def keyword_overlap_scores(job_text: str, resume_texts: list[str]) -> np.ndarray:
    """Share of the job's distinct keywords that appear verbatim in each resume.

    No synonyms, no lemmatisation: "ML" and "machine learning" are different words.
    """
    job_terms = set(simple_tokens(normalize_text(job_text)))
    if not job_terms:
        return np.zeros(len(resume_texts))
    scores = []
    for text in resume_texts:
        terms = set(simple_tokens(normalize_text(text)))
        scores.append(len(job_terms & terms) / len(job_terms))
    return np.asarray(scores)


def tfidf_keyword_scores(job_text: str, resume_texts: list[str]) -> np.ndarray:
    """TF-IDF cosine on raw keywords (no skill normalisation)."""
    job = " ".join(simple_tokens(normalize_text(job_text)))
    docs = [" ".join(simple_tokens(normalize_text(t))) for t in resume_texts]
    return tfidf_similarity([job], docs)[0]
