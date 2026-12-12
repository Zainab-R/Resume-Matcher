"""Run with:  python -m pytest -q"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matcher import MatchConfig, MatchEngine, ParseError, extract_text, gap_report_markdown  # noqa: E402
from matcher.baselines import keyword_overlap_scores  # noqa: E402
from matcher.preprocess import anonymize, fix_mojibake, normalize_text  # noqa: E402
from matcher.skills import SkillExtractor, skill_token, split_job_requirements  # noqa: E402

JOB = """Data Scientist
Requirements:
- Python and SQL
- Machine learning and deep learning (TensorFlow or PyTorch)
- Communication skills
Nice to have:
- Docker
- Spark is a plus
"""
GOOD = ("Data scientist. Built ML and predictive modelling pipelines in Python 3 with sklearn. "
        "Trained neural networks in TensorFlow. Wrote SQL queries. Strong communication skills. "
        "Python, TensorFlow, Machine Learning, SQL, Docker.")
BAD = "Civil engineer experienced in AutoCAD, site supervision, surveying and concrete structures."


@pytest.fixture(scope="module")
def extractor():
    return SkillExtractor()


@pytest.fixture(scope="module")
def engine(extractor):
    return MatchEngine(MatchConfig(use_sbert=False), extractor)


# ----------------------------------------------------------------- parsing
def test_txt_bytes_roundtrip():
    text = "Python developer with Django and REST API experience." * 2
    assert "Django" in extract_text(text.encode(), "cv.txt")


def test_docx_with_table(tmp_path):
    import docx
    d = docx.Document()
    d.add_paragraph("Summary: backend developer with many years of experience")
    t = d.add_table(rows=1, cols=2)
    t.rows[0].cells[0].text, t.rows[0].cells[1].text = "Skills", "Kubernetes, Terraform"
    path = tmp_path / "cv.docx"
    d.save(path)
    assert "Kubernetes" in extract_text(path)


def test_pdf(tmp_path):
    from reportlab.pdfgen import canvas
    path = tmp_path / "cv.pdf"
    c = canvas.Canvas(str(path))
    c.drawString(72, 720, "Java developer skilled in Spring Boot and Hibernate.")
    c.save()
    assert "Spring Boot" in extract_text(path)


def test_empty_pdf_is_rejected(tmp_path):
    from reportlab.pdfgen import canvas
    path = tmp_path / "scan.pdf"
    c = canvas.Canvas(str(path))
    c.rect(100, 100, 200, 200)  # a drawing, no text layer: like a scanned image
    c.save()
    with pytest.raises(ParseError, match="scanned"):
        extract_text(path)


def test_unsupported_extension():
    with pytest.raises(ParseError):
        extract_text(b"hello", "cv.png")


def test_file_like_object():
    buf = io.BytesIO(b"Experienced QA engineer: Selenium, JMeter, Postman and Jira.")
    buf.name = "cv.txt"
    assert "Selenium" in extract_text(buf)


# ----------------------------------------------------------------- preprocessing
def test_anonymize_removes_contact_and_sensitive_lines():
    text = "Ayesha\nayesha@mail.com | +92 300 1234567\nGender: Female\nDate of Birth: 1 Jan 2000\nSkills: Python"
    out = anonymize(text)
    assert "@" not in out and "1234567" not in out
    assert "Female" not in out and "2000" not in out
    assert "Python" in out


def test_fix_mojibake():
    assert fix_mojibake("NaÃ¯ve Bayes") == "Naïve Bayes"
    assert normalize_text("Café") == "Café"


# ----------------------------------------------------------------- skills
def test_synonyms_map_to_one_skill(extractor):
    skills = extractor.extract_skills("ML, machine learning and predictive modeling")
    assert skills == {"Machine Learning"}


def test_symbols_and_plurals(extractor):
    skills = extractor.extract_skills("C++, C#, .NET Core, Node.js, CI/CD and REST APIs")
    assert {"C++", "C#", ".NET", "Node.js", "CI/CD", "REST API"} <= skills


def test_ambiguous_single_letters(extractor):
    assert {"R", "Go"} <= extractor.extract_skills("Languages: Python, R, Go")
    assert not ({"R", "Go"} & extractor.extract_skills("Led the R&D team. Go to market plan. The rest of the team."))
    assert "REST API" not in extractor.extract_skills("the rest of the team")


def test_skill_token_unique():
    assert len({skill_token(s) for s in ["C", "C++", "C#", ".NET"]}) == 4


def test_required_vs_preferred(extractor):
    required, preferred = split_job_requirements(JOB, extractor)
    assert {"Python", "SQL", "Machine Learning", "TensorFlow"} <= required
    assert {"Docker", "Apache Spark"} <= preferred
    assert not (required & preferred)


# ----------------------------------------------------------------- engine
def test_good_resume_beats_bad(engine):
    good, bad = engine.match(GOOD, JOB), engine.match(BAD, JOB)
    assert good.score > bad.score + 20
    assert "Machine Learning" in good.matched_skills
    assert "Python" in bad.missing_required


def test_related_skill_partial_credit(engine):
    job = "Requirements:\n- React\n- JavaScript\n"
    with_angular = engine.match("Frontend developer: Angular, JavaScript, HTML", job)
    without = engine.match("Frontend developer: JavaScript, HTML, CSS", job)
    assert ("React", "Angular") in with_angular.related_skills
    assert with_angular.skill_score > without.skill_score


def test_rank_orders_and_numbers(engine):
    results = engine.rank([("bad", BAD), ("good", GOOD)], JOB)
    assert [r.candidate_id for r in results] == ["good", "bad"]
    assert [r.rank for r in results] == [1, 2]
    assert all(0 <= r.score <= 100 for r in results)


def test_sensitive_attributes_do_not_change_score(engine):
    base = engine.match(GOOD, JOB).score
    for extra in ["Gender: Female", "Gender: Male", "Age: 45", "Religion: Islam", "Marital Status: Married"]:
        assert engine.match(extra + "\n" + GOOD, JOB).score == pytest.approx(base)


def test_response_time_under_5s(engine):
    result = engine.match(GOOD * 20, JOB)
    assert result.elapsed_ms < 5000


def test_report_markdown(engine):
    report = gap_report_markdown(engine.match(GOOD, JOB))
    assert "Match score" in report and "Missing required" in report


def test_keyword_baseline_misses_synonyms():
    job = "machine learning"
    scores = keyword_overlap_scores(job, ["ML and predictive modeling", "machine learning"])
    assert scores[0] < scores[1]


def test_sbert_path_with_fake_model(extractor, monkeypatch):
    """Exercise the Sentence-BERT branch without downloading a model."""
    import matcher.engine as eng

    class FakeSbert:
        def similarity(self, queries, docs):
            return np.array([[0.9 if "TensorFlow" in d else 0.1 for d in docs]])

    monkeypatch.setattr(eng, "load_sbert", lambda name: FakeSbert())
    e = MatchEngine(MatchConfig(use_sbert=True), extractor)
    assert e.semantic_method == "sbert"
    good, bad = e.match(GOOD, JOB), e.match(BAD, JOB)
    assert good.semantic_score == pytest.approx(1.0) and bad.semantic_score == pytest.approx(0.0)
    assert good.score > bad.score


def test_sbert_chunking():
    from matcher.encoders import SbertEncoder
    enc = SbertEncoder.__new__(SbertEncoder)
    enc.chunk_words = 120
    words = " ".join(f"w{i}" for i in range(300))
    chunks = enc._chunks(words)
    assert chunks[0].split()[0] == "w0" and chunks[-1].split()[-1] == "w299"
    assert all(len(c.split()) <= 120 for c in chunks)
