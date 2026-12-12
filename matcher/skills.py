"""Skill extraction with spaCy rule-based Named Entity Recognition.

Every alias in the taxonomy becomes an ``EntityRuler`` pattern labelled
``SKILL`` whose ``id`` is the canonical skill name. This gives synonym
normalisation for free: "ML", "machine learning" and "predictive modeling"
all come out as the entity id "Machine Learning".
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import spacy

from .preprocess import is_content_token, lemmatize

DEFAULT_TAXONOMY = Path(__file__).parent / "data" / "skills_taxonomy.json"

# Tokens that show a case-sensitive one-letter skill ("R", "C", "Go") sits in a list.
_LIST_NEIGHBOURS = {",", ";", "/", "|", "(", ")", ":", "and", "&", "or", "•", "-"}


@dataclass(frozen=True)
class Skill:
    name: str
    type: str  # "technical" | "soft"
    category: str
    group: str = ""  # skills in the same group are "related" (e.g. React ~ Angular)


@dataclass
class SkillMention:
    skill: str
    text: str
    start_char: int
    end_char: int


@dataclass
class SkillTaxonomy:
    skills: dict[str, Skill]
    aliases: dict[str, list[str]]  # canonical name -> lower-case aliases
    case_sensitive: dict[str, list[str]] = field(default_factory=dict)

    @classmethod
    def load(cls, paths: Iterable[str | Path] | None = None) -> "SkillTaxonomy":
        """Load the curated taxonomy plus any extra lists imported into matcher/data
        (``extra_*.json``, written by scripts/import_skills.py). Curated entries win."""
        if paths is None:
            paths = [DEFAULT_TAXONOMY, *sorted(DEFAULT_TAXONOMY.parent.glob("extra_*.json"))]
        skills: dict[str, Skill] = {}
        aliases: dict[str, list[str]] = {}
        case_sensitive: dict[str, list[str]] = {}
        for path in paths:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            for entry in data["skills"]:
                name = entry["name"]
                if name not in skills:
                    skills[name] = Skill(name, entry.get("type", "technical"),
                                         entry.get("category", "Other"), entry.get("group", ""))
                merged = aliases.setdefault(name, [])
                for alias in entry.get("aliases", []) + [name.lower()]:
                    alias = alias.lower().strip()
                    if alias and alias not in merged:
                        merged.append(alias)
            for name, forms in data.get("case_sensitive_aliases", {}).items():
                case_sensitive.setdefault(name, []).extend(forms)
        return cls(skills, aliases, case_sensitive)

    def related(self, a: str, b: str) -> bool:
        ga, gb = self.skills[a].group, self.skills[b].group
        return bool(ga) and ga == gb and a != b


class SkillExtractor:
    """Find skills in free text and map them to canonical taxonomy names."""

    def __init__(self, taxonomy: SkillTaxonomy | None = None):
        self.taxonomy = taxonomy or SkillTaxonomy.load()
        self.nlp = spacy.blank("en")
        ruler = self.nlp.add_pipe(
            "entity_ruler",
            config={"phrase_matcher_attr": "LOWER", "overwrite_ents": True},
        )
        ruler.add_patterns(self._build_patterns())
        self._case_sensitive_names = set(self.taxonomy.case_sensitive)

    # ------------------------------------------------------------------ patterns
    def _build_patterns(self) -> list[dict]:
        patterns, seen = [], set()
        for name, aliases in self.taxonomy.aliases.items():
            for alias in aliases:
                for form in self._variants(alias):
                    if form in seen:
                        continue
                    seen.add(form)
                    patterns.append({"label": "SKILL", "pattern": form, "id": name})
        for name, forms in self.taxonomy.case_sensitive.items():
            for form in forms:
                patterns.append({"label": "SKILL", "pattern": [{"ORTH": form}], "id": name})
        return patterns

    @staticmethod
    def _variants(alias: str) -> list[str]:
        """Alias plus a simple plural ("rest api" -> "rest apis")."""
        forms = [alias]
        if len(alias) >= 4 and alias[-1].isalpha() and not alias.endswith("s"):
            forms.append(alias + "s")
        return forms

    # ------------------------------------------------------------------ extraction
    def doc(self, text: str):
        return self.nlp(text)

    def mentions(self, text: str, doc=None) -> list[SkillMention]:
        doc = doc if doc is not None else self.doc(text)
        found = []
        for ent in doc.ents:
            if ent.label_ != "SKILL":
                continue
            if ent.ent_id_ in self._case_sensitive_names and len(ent) == 1 and not self._in_list(ent):
                continue
            found.append(SkillMention(ent.ent_id_, ent.text, ent.start_char, ent.end_char))
        return found

    @staticmethod
    def _in_list(ent) -> bool:
        doc = ent.doc
        prev_tok = doc[ent.start - 1].text.lower() if ent.start > 0 else "\n"
        next_tok = doc[ent.end].text.lower() if ent.end < len(doc) else "\n"
        if next_tok == "&":  # "R&D"
            return False
        return prev_tok in _LIST_NEIGHBOURS or next_tok in _LIST_NEIGHBOURS or "\n" in (prev_tok + next_tok)

    def extract(self, text: str) -> dict[str, list[str]]:
        """Canonical skill -> list of surface forms found (in order of appearance)."""
        result: dict[str, list[str]] = {}
        for m in self.mentions(text):
            forms = result.setdefault(m.skill, [])
            if m.text not in forms:
                forms.append(m.text)
        return result

    def extract_skills(self, text: str) -> set[str]:
        return set(self.extract(text))

    def analyze(self, text: str) -> tuple[dict[str, list[str]], dict[str, int], list[str]]:
        """One spaCy pass: (skill -> surface forms, skill -> mention count, normalised tokens)."""
        doc = self.doc(text)
        mentions = self.mentions(text, doc)
        forms: dict[str, list[str]] = {}
        counts: dict[str, int] = {}
        for m in mentions:
            counts[m.skill] = counts.get(m.skill, 0) + 1
            seen = forms.setdefault(m.skill, [])
            if m.text not in seen:
                seen.append(m.text)
        return forms, counts, self.normalized_tokens(text, doc, mentions)

    # ------------------------------------------------------------------ text for vectors
    def normalized_tokens(self, text: str, doc=None, mentions=None) -> list[str]:
        """Lower-cased, lemmatised content tokens where every skill mention is
        replaced by one canonical token (e.g. ``skill_machine_learning``).

        Feeding this to TF-IDF means "ML" in a resume and "machine learning" in
        a job ad count as the same term.
        """
        doc = doc if doc is not None else self.doc(text)
        mentions = mentions if mentions is not None else self.mentions(text, doc)
        valid = {(m.start_char, m.end_char): m.skill for m in mentions}
        skill_starts = {}
        for ent in doc.ents:
            key = (ent.start_char, ent.end_char)
            if key in valid:
                skill_starts[ent.start] = (ent.end, valid[key])
        tokens, i = [], 0
        while i < len(doc):
            if i in skill_starts:
                end, skill = skill_starts[i]
                tokens.append(skill_token(skill))
                i = end
                continue
            low = doc[i].lower_
            if is_content_token(low):
                tokens.append(lemmatize(low))
            i += 1
        return tokens


def skill_token(name: str) -> str:
    """Stable single token for a skill: C++ -> skill_cplusplus, .NET -> skill_dotnet."""
    slug = name.lower().replace("+", "plus").replace("#", "sharp").replace(".", "dot")
    return "skill_" + re.sub(r"[^a-z0-9]+", "_", slug).strip("_")


# ---------------------------------------------------------------------------
# Job description: which skills are required and which are only "nice to have"
# ---------------------------------------------------------------------------
_PREFERRED_HEADER = re.compile(
    r"^\W*(preferred|nice[- ]to[- ]have|bonus|good[- ]to[- ]have|desirable|"
    r"plus|optional|additional|would be a plus)\b", re.I)
_REQUIRED_HEADER = re.compile(
    r"^\W*(requirements?|required|must[- ]have|qualifications?|responsibilities|"
    r"what you.?ll need|what we.?re looking for|skills|key skills|essential|"
    r"technical skills|you have|minimum)\b", re.I)
_PREFERRED_INLINE = re.compile(
    r"(nice[- ]to[- ]have|is a plus|are a plus|a plus\b|preferred|bonus|"
    r"good[- ]to[- ]have|desirable|familiarity with|exposure to|optional)", re.I)


def split_job_requirements(job_text: str, extractor: SkillExtractor) -> tuple[set[str], set[str]]:
    """Return (required, preferred) canonical skills from a job description.

    A skill counts as *preferred* only if every line that mentions it is in a
    "preferred / nice to have" section or carries an inline cue such as
    "is a plus". Anything else is treated as required.
    """
    required, preferred = set(), set()
    section = "required"
    for line in job_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        is_short = len(stripped) <= 60
        if is_short and _PREFERRED_HEADER.match(stripped):
            section = "preferred"
        elif is_short and _REQUIRED_HEADER.match(stripped):
            section = "required"
        skills = extractor.extract_skills(stripped)
        if not skills:
            continue
        line_preferred = section == "preferred" or bool(_PREFERRED_INLINE.search(stripped))
        (preferred if line_preferred else required).update(skills)
    preferred -= required
    return required, preferred
