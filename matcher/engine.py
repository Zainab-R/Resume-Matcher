"""Matching, ranking and skill-gap analysis.

Final score (0-100) = weighted mix of
  * skill score    - weighted coverage of the job's skills (required > preferred,
                     partial credit for a related skill, e.g. Angular for React)
  * semantic score - Sentence-BERT cosine similarity between resume and job
  * tfidf score    - TF-IDF cosine on skill-normalised, lemmatised text
If a component is unavailable (no SBERT, no skills found in the job), its weight
is shared out among the remaining components.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .encoders import DEFAULT_SBERT_MODEL, fixed_idf_similarity, load_sbert, load_term_idf, tfidf_similarity
from .preprocess import anonymize, normalize_text
from .skills import SkillExtractor, split_job_requirements

SKILL_IDF_FILE = Path(__file__).parent / "data" / "skill_idf.json"


@dataclass
class MatchConfig:
    w_skills: float = 0.40
    w_semantic: float = 0.30
    w_tfidf: float = 0.30
    required_weight: float = 1.0
    preferred_weight: float = 0.5
    soft_skill_factor: float = 0.5   # soft skills count half as much as technical ones
    related_credit: float = 0.5      # credit for a related skill (same taxonomy group)
    # Rare skills (Solidity) say more about fit than common ones (SQL, Git):
    # each job skill is weighted by its inverse document frequency over resumes.
    use_skill_idf: bool = True
    min_pool_for_idf: int = 20       # smaller pools use the bundled skill_idf.json
    # A skill mentioned once counts less than one used throughout the resume.
    use_mention_strength: bool = True
    strength_base: float = 0.6       # credit for 1 mention; +strength_step per extra mention, max 1
    strength_step: float = 0.2
    # Coverage asks "does the resume have what the job needs?" (recall). Focus asks
    # "is the resume mostly about this job?" (precision), so a generalist who lists
    # 40 technologies does not beat a specialist. skill score = coverage^(1-f) * focus^f
    focus_weight: float = 0.5
    use_sbert: bool = True
    sbert_model: str = DEFAULT_SBERT_MODEL
    anonymize: bool = True
    use_fixed_idf: bool = True       # use matcher/data/term_idf.json when present
    # Cosine values are squeezed into 0..1 with these calibration bounds so the
    # final percentage is readable. They do not change the ranking order.
    sbert_floor: float = 0.15
    sbert_ceiling: float = 0.80
    tfidf_floor: float = 0.0
    tfidf_ceiling: float = 0.45


@dataclass
class Document:
    doc_id: str
    text: str                       # cleaned (and anonymised) text
    skills: dict[str, list[str]]    # canonical skill -> surface forms
    tokens: str                     # skill-normalised tokens for TF-IDF
    counts: dict[str, int] = field(default_factory=dict)  # canonical skill -> mentions


@dataclass
class JobProfile(Document):
    required: set[str] = field(default_factory=set)
    preferred: set[str] = field(default_factory=set)


@dataclass
class MatchResult:
    candidate_id: str
    score: float
    skill_score: float | None
    semantic_score: float | None
    tfidf_score: float
    matched_skills: list[str]
    missing_required: list[str]
    missing_preferred: list[str]
    related_skills: list[tuple[str, str]]   # (job skill, resume skill that partly covers it)
    extra_skills: list[str]                 # resume skills the job did not ask for
    semantic_method: str
    coverage: float | None = None           # share of the job's (weighted) skills the resume has
    focus: float | None = None              # share of the resume's skills that the job asks for
    elapsed_ms: float = 0.0
    rank: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _scale(value: float, floor: float, ceiling: float) -> float:
    return float(np.clip((value - floor) / (ceiling - floor), 0.0, 1.0))


class MatchEngine:
    def __init__(self, config: MatchConfig | None = None, extractor: SkillExtractor | None = None):
        self.config = config or MatchConfig()
        self.extractor = extractor or SkillExtractor()
        self.taxonomy = self.extractor.taxonomy
        self._sbert = None
        if self.config.use_sbert:
            self._sbert = load_sbert(self.config.sbert_model)
        self._background_idf = self._load_background_idf()

    @staticmethod
    def _load_background_idf() -> dict[str, float]:
        try:
            return json.loads(SKILL_IDF_FILE.read_text(encoding="utf-8"))["idf"]
        except (OSError, ValueError, KeyError):
            return {}

    @property
    def semantic_method(self) -> str:
        return "sbert" if self._sbert is not None else "off"

    # ------------------------------------------------------------------ preparation
    def _clean(self, raw: str) -> str:
        text = normalize_text(raw)
        return anonymize(text) if self.config.anonymize else text

    def prepare_resume(self, raw_text: str, doc_id: str = "resume") -> Document:
        text = self._clean(raw_text)
        forms, counts, tokens = self.extractor.analyze(text)
        return Document(doc_id, text, forms, " ".join(tokens), counts)

    def prepare_job(self, raw_text: str, doc_id: str = "job") -> JobProfile:
        text = normalize_text(raw_text)
        required, preferred = split_job_requirements(text, self.extractor)
        forms, counts, tokens = self.extractor.analyze(text)
        return JobProfile(doc_id, text, forms, " ".join(tokens), counts,
                          required=required, preferred=preferred)

    # ------------------------------------------------------------------ skill score
    @staticmethod
    def skill_idf(resumes: list[Document]) -> dict[str, float]:
        """Smoothed IDF of every skill over a set of resumes."""
        n = len(resumes)
        df: dict[str, int] = {}
        for r in resumes:
            for s in r.skills:
                df[s] = df.get(s, 0) + 1
        return {s: math.log((n + 1) / (d + 1)) + 1.0 for s, d in df.items()} | {"__default__": math.log(n + 1) + 1.0}

    def _skill_weight(self, skill: str, required: bool, idf: dict[str, float] | None) -> float:
        w = self.config.required_weight if required else self.config.preferred_weight
        if self.taxonomy.skills[skill].type == "soft":
            w *= self.config.soft_skill_factor
        if idf:
            w *= idf.get(skill, idf.get("__default__", 1.0))
        return w

    def _strength(self, resume: Document, skill: str) -> float:
        if not self.config.use_mention_strength:
            return 1.0
        c = self.config
        mentions = max(1, resume.counts.get(skill, 1))
        return min(1.0, c.strength_base + c.strength_step * (mentions - 1))

    def _focus(self, resume: Document, asked: set[str], idf: dict[str, float] | None) -> float:
        """Share of the resume's (IDF-weighted) technical skill mentions that the job asks for."""
        total = relevant = 0.0
        for skill, count in resume.counts.items():
            if self.taxonomy.skills[skill].type != "technical":
                continue
            w = math.log1p(count) * ((idf or {}).get(skill, (idf or {}).get("__default__", 1.0)) if idf else 1.0)
            total += w
            if skill in asked:
                relevant += w
            elif any(self.taxonomy.related(skill, a) for a in asked):
                relevant += w * self.config.related_credit
        return relevant / total if total else 0.0

    def skill_analysis(self, resume: Document, job: JobProfile, idf: dict[str, float] | None = None) -> dict:
        if idf is None and self.config.use_skill_idf:
            idf = self._background_idf or None
        have = set(resume.skills)
        total = earned = 0.0
        matched, missing_req, missing_pref, related = [], [], [], []
        for required, skills in ((True, job.required), (False, job.preferred)):
            for skill in sorted(skills):
                w = self._skill_weight(skill, required, idf)
                total += w
                if skill in have:
                    earned += w * self._strength(resume, skill)
                    matched.append(skill)
                    continue
                partner = next((h for h in sorted(have) if self.taxonomy.related(skill, h)), None)
                if partner:
                    earned += w * self.config.related_credit * self._strength(resume, partner)
                    related.append((skill, partner))
                (missing_req if required else missing_pref).append(skill)
        asked = job.required | job.preferred
        coverage = (earned / total) if total else None
        focus = self._focus(resume, asked, idf)
        f = self.config.focus_weight
        score = None if coverage is None else (coverage ** (1 - f)) * (focus ** f)
        return {
            "score": score,
            "coverage": coverage,
            "focus": focus,
            "matched": matched,
            "missing_required": missing_req,
            "missing_preferred": missing_pref,
            "related": related,
            "extra": sorted(have - asked),
        }

    # ------------------------------------------------------------------ combine
    def _combine(self, skill: float | None, semantic: float | None, tfidf: float) -> float:
        c = self.config
        parts = [(c.w_tfidf, tfidf)]
        if skill is not None:
            parts.append((c.w_skills, skill))
        if semantic is not None:
            parts.append((c.w_semantic, semantic))
        weight = sum(w for w, _ in parts)
        return 100.0 * sum(w * v for w, v in parts) / weight if weight else 0.0

    def rank_prepared(self, resumes: list[Document], job: JobProfile,
                      background: list[str] | None = None) -> list[MatchResult]:
        if not resumes:
            return []
        start = time.perf_counter()
        c = self.config
        term_idf = load_term_idf() if c.use_fixed_idf else None
        if term_idf:
            tfidf = fixed_idf_similarity([job.tokens], [r.tokens for r in resumes], *term_idf)[0]
        else:  # no bundled IDF: learn it from the resumes being ranked
            tfidf = tfidf_similarity([job.tokens], [r.tokens for r in resumes], background)[0]
        idf = None
        if c.use_skill_idf:
            idf = self.skill_idf(resumes) if len(resumes) >= c.min_pool_for_idf else (self._background_idf or None)
        semantic = None
        if self._sbert is not None:
            semantic = self._sbert.similarity([job.text], [r.text for r in resumes])[0]

        results = []
        for i, resume in enumerate(resumes):
            sk = self.skill_analysis(resume, job, idf)
            tf = _scale(float(tfidf[i]), c.tfidf_floor, c.tfidf_ceiling)
            sem = _scale(float(semantic[i]), c.sbert_floor, c.sbert_ceiling) if semantic is not None else None
            results.append(MatchResult(
                candidate_id=resume.doc_id,
                score=round(self._combine(sk["score"], sem, tf), 2),
                skill_score=None if sk["score"] is None else round(sk["score"], 4),
                semantic_score=None if sem is None else round(sem, 4),
                tfidf_score=round(tf, 4),
                matched_skills=sk["matched"],
                missing_required=sk["missing_required"],
                missing_preferred=sk["missing_preferred"],
                related_skills=sk["related"],
                extra_skills=sk["extra"],
                semantic_method=self.semantic_method,
                coverage=None if sk["coverage"] is None else round(sk["coverage"], 4),
                focus=round(sk["focus"], 4),
            ))
        per_resume_ms = 1000 * (time.perf_counter() - start) / len(resumes)
        results.sort(key=lambda r: r.score, reverse=True)
        for rank, r in enumerate(results, 1):
            r.rank = rank
            r.elapsed_ms = round(per_resume_ms, 1)
        return results

    # ------------------------------------------------------------------ public API
    def match(self, resume_text: str, job_text: str, resume_id: str = "resume") -> MatchResult:
        """Score one resume against one job description."""
        start = time.perf_counter()
        result = self.rank_prepared([self.prepare_resume(resume_text, resume_id)], self.prepare_job(job_text))[0]
        result.elapsed_ms = round(1000 * (time.perf_counter() - start), 1)
        return result

    def rank(self, resumes: list[tuple[str, str]], job_text: str) -> list[MatchResult]:
        """Rank ``[(candidate_id, resume_text), ...]`` for one job (best first)."""
        start = time.perf_counter()
        prepared = [self.prepare_resume(text, cid) for cid, text in resumes]
        results = self.rank_prepared(prepared, self.prepare_job(job_text))
        per_resume = round(1000 * (time.perf_counter() - start) / max(1, len(resumes)), 1)
        for r in results:
            r.elapsed_ms = per_resume
        return results
