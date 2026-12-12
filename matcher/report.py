"""Human-readable skill-gap report (objective 4)."""
from __future__ import annotations

from .engine import JobProfile, MatchResult


# Bands calibrated on the Kaggle IT resumes: resumes of the right category had a
# median score of ~41, resumes of other categories ~2 (see README, Evaluation).
VERDICT_BANDS = [(60, "Strong match"), (40, "Good match"), (20, "Partial match"), (0, "Weak match")]


def verdict(score: float) -> str:
    return next(label for limit, label in VERDICT_BANDS if score >= limit)


def gap_report_markdown(result: MatchResult, job: JobProfile | None = None) -> str:
    lines = [
        f"# Skill-gap report: {result.candidate_id}",
        "",
        f"**Match score:** {result.score:.1f}% ({verdict(result.score)})",
        "",
        "| Component | Value |",
        "|---|---|",
        f"| Skill match | {_pct(result.skill_score)} |",
        f"| - coverage (job skills the resume has) | {_pct(result.coverage)} |",
        f"| - focus (resume skills the job needs) | {_pct(result.focus)} |",
        f"| Semantic similarity (Sentence-BERT) | "
        f"{_pct(result.semantic_score) if result.semantic_score is not None else 'off'} |",
        f"| TF-IDF similarity | {_pct(result.tfidf_score)} |",
        "",
        f"## Matched skills ({len(result.matched_skills)})",
        _bullets(result.matched_skills),
        "",
        f"## Missing required skills ({len(result.missing_required)})",
        _bullets(result.missing_required),
        "",
        f"## Missing preferred skills ({len(result.missing_preferred)})",
        _bullets(result.missing_preferred),
    ]
    if result.related_skills:
        lines += ["", "## Partly covered by a related skill",
                  _bullets([f"{need} (has {have})" for need, have in result.related_skills])]
    if result.missing_required:
        lines += ["", "## Suggestions for the candidate",
                  _bullets([f"Add evidence of **{s}** (a project, course or certification) if you have it, "
                            f"or consider learning it for this role." for s in result.missing_required[:6]])]
    lines += ["", "_Decision-support only: a recruiter should review every candidate._"]
    return "\n".join(lines)


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {i}" for i in items) if items else "- (none)"
