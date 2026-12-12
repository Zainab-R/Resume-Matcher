"""Automated Skill and Resume Matching Engine."""
from .engine import JobProfile, MatchConfig, MatchEngine, MatchResult
from .parser import ParseError, extract_text
from .report import gap_report_markdown, verdict
from .skills import SkillExtractor, SkillTaxonomy, split_job_requirements

__all__ = [
    "MatchEngine", "MatchConfig", "MatchResult", "JobProfile",
    "SkillExtractor", "SkillTaxonomy", "split_job_requirements",
    "extract_text", "ParseError", "gap_report_markdown", "verdict",
]
__version__ = "1.0.0"
