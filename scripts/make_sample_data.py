"""Generate a small synthetic resume set (PDF / DOCX / TXT) for demos and smoke tests.

The resumes are FAKE and only exist so that every script and the web app can be
run before the Kaggle data is downloaded. Results on this data are NOT the
results to report: evaluate on the real Kaggle dataset and on resumes you
labelled by hand (see README).

Usage:
    python scripts/make_sample_data.py            # writes data/sample/
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matcher.skills import SkillExtractor, split_job_requirements  # noqa: E402

CATEGORY_JOBS = {
    "Data Science": "data_scientist.txt",
    "Java Developer": "java_developer.txt",
    "Python Developer": "python_developer.txt",
    "DevOps Engineer": "devops_engineer.txt",
    "Web Designing": "web_designer.txt",
    "Testing": "qa_engineer.txt",
    "Network Security Engineer": "network_security_engineer.txt",
    "Database": "database_administrator.txt",
}
TITLES = {
    "Data Science": ["Data Scientist", "Machine Learning Engineer", "Data Analyst"],
    "Java Developer": ["Java Developer", "Backend Engineer", "Software Engineer"],
    "Python Developer": ["Python Developer", "Backend Developer", "Software Engineer"],
    "DevOps Engineer": ["DevOps Engineer", "Site Reliability Engineer", "Cloud Engineer"],
    "Web Designing": ["Web Designer", "Front-end Developer", "UI Designer"],
    "Testing": ["QA Engineer", "Software Tester", "SDET"],
    "Network Security Engineer": ["Network Engineer", "Security Analyst", "Network Security Engineer"],
    "Database": ["Database Administrator", "Database Developer", "SQL Developer"],
}
GENERIC = ["Git", "Agile", "Communication", "Teamwork", "Problem Solving", "Jira",
           "Time Management", "Microsoft Office", "Linux", "SQL"]
SENTENCES = [
    "Developed and maintained features using {a} and {b}.",
    "Worked closely with the product team, applying {a} to deliver releases on time.",
    "Improved system reliability by introducing {a} practices together with {b}.",
    "Built internal tools with {a}, reducing manual effort by {n}%.",
    "Collaborated with cross-functional teams on {a} and {b} initiatives.",
    "Designed solutions based on {a}; mentored two interns in {b}.",
    "Automated recurring tasks with {a} and documented the process.",
]
UNIVERSITIES = ["Air University", "COMSATS University", "FAST NUCES", "Bahauddin Zakariya University", "UET Lahore"]
COMPANIES = ["Techlogix", "Systems Ltd", "Arbisoft", "NetSol", "10Pearls", "Contour Software", "a fintech startup"]


def surface_form(skill: str, extractor: SkillExtractor, rng: random.Random, synonym_rate: float) -> str:
    """Pick how the skill is written: canonical name or one of its synonyms."""
    aliases = [a for a in extractor.taxonomy.aliases[skill] if a != skill.lower() and len(a) > 2]
    if aliases and rng.random() < synonym_rate:
        form = rng.choice(aliases)
        return form if any(ch.isupper() for ch in form) else form.title() if len(form) > 4 else form.upper()
    return skill


def build_resume(idx: int, category: str, tier: str, pools: dict[str, list[str]],
                 extractor: SkillExtractor, rng: random.Random) -> tuple[str, list[str], dict]:
    core = pools[category]
    share = {"strong": (0.75, 0.95), "medium": (0.45, 0.65), "weak": (0.2, 0.35)}[tier]
    k = max(2, round(len(core) * rng.uniform(*share)))
    skills = rng.sample(core, k)
    skills += rng.sample(GENERIC, rng.randint(2, 4))
    other = rng.choice([c for c in pools if c != category])
    skills += rng.sample(pools[other], rng.randint(1, 4 if tier == "weak" else 2))
    skills = list(dict.fromkeys(skills))  # dedupe, keep order
    synonym_rate = 0.5
    forms = {s: surface_form(s, extractor, rng, synonym_rate) for s in skills}

    title = rng.choice(TITLES[category])
    years = rng.randint(1, 9)
    tech = [s for s in skills if extractor.taxonomy.skills[s].type == "technical"]
    soft = [s for s in skills if s not in tech]
    listed = tech[: max(3, int(len(tech) * 0.6))]
    in_text = tech[len(listed):] + rng.sample(listed, min(3, len(listed)))
    lines = [
        f"Candidate {idx:03d}",
        f"candidate{idx:03d}@example.com | +92 300 00{idx:05d} | Multan, Pakistan",
    ]
    if idx % 3 == 0:
        lines.append(f"Gender: {'Female' if idx % 2 else 'Male'}")
    lines += [
        "",
        "SUMMARY",
        f"{title} with {years} years of experience in "
        f"{', '.join(forms[s] for s in tech[:2])} and {forms[tech[2]]}.",
        "",
        "SKILLS",
        ", ".join(forms[s] for s in listed),
    ]
    if soft:
        lines += ["", "STRENGTHS", ", ".join(forms[s] for s in soft)]
    lines += [
        "",
        "EXPERIENCE",
    ]
    written = set(tech[:3]) | set(listed) | set(soft)
    meta = {"title": title, "skills_listed": listed, "skills_in_text": in_text}
    pairs = in_text[:]
    rng.shuffle(pairs)
    for job_no in range(2):
        lines.append(f"{title} - {rng.choice(COMPANIES)} ({2024 - 2 * job_no - 2} - {2024 - 2 * job_no})")
        for _ in range(2):
            a = pairs.pop() if pairs else rng.choice(listed)
            b = pairs.pop() if pairs else rng.choice(listed)
            sentence = rng.choice(SENTENCES)
            lines.append("- " + sentence.format(a=forms[a], b=forms[b], n=rng.randint(15, 60)))
            written |= {a, b} if "{b}" in sentence else {a}
            if "mentored" in sentence:
                written.add("Leadership")  # "mentored" is a Leadership cue in the taxonomy
    lines += ["", "EDUCATION", f"BS Computer Science - {rng.choice(UNIVERSITIES)}"]
    return "\n".join(lines), sorted(written), meta


def write_txt(path: Path, text: str):
    path.write_text(text, encoding="utf-8")


def write_docx(path: Path, text: str):
    import docx

    document = docx.Document()
    parts = text.split("\nSKILLS\n")  # put the skills line in a table
    for line in parts[0].splitlines():
        document.add_paragraph(line)
    if len(parts) > 1:
        skills_line, rest = parts[1].split("\n", 1)
        document.add_paragraph("SKILLS")
        table = document.add_table(rows=1, cols=2)  # skills inside a table, like many templates
        table.rows[0].cells[0].text = "Technical"
        table.rows[0].cells[1].text = skills_line
        for line in rest.splitlines():
            document.add_paragraph(line)
    document.save(path)


def write_pdf(path: Path, text: str):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
    from xml.sax.saxutils import escape

    styles = getSampleStyleSheet()
    story = []
    for line in text.splitlines():
        if not line.strip():
            story.append(Spacer(1, 6))
        elif line.isupper():
            story.append(Paragraph(f"<b>{escape(line)}</b>", styles["Heading4"]))
        else:
            story.append(Paragraph(escape(line), styles["Normal"]))
    SimpleDocTemplate(str(path), pagesize=A4).build(story)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(ROOT / "data" / "sample"))
    parser.add_argument("--per-category", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out)
    (out / "resumes").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)

    extractor = SkillExtractor()
    pools = {}
    for category, job_file in CATEGORY_JOBS.items():
        text = (ROOT / "data" / "jobs" / job_file).read_text(encoding="utf-8")
        required, preferred = split_job_requirements(text, extractor)
        pools[category] = sorted(s for s in required | preferred
                                 if extractor.taxonomy.skills[s].type == "technical")

    writers = [(".pdf", write_pdf), (".docx", write_docx), (".txt", write_txt)]
    rows, gold = [], {}
    idx = 0
    tiers = ["strong", "strong", "strong", "medium", "medium", "medium", "weak", "weak"]
    for category in CATEGORY_JOBS:
        for j in range(args.per_category):
            idx += 1
            tier = tiers[j % len(tiers)]
            text, skills, meta = build_resume(idx, category, tier, pools, extractor, rng)
            ext, writer = writers[idx % 3]
            name = f"resume_{idx:03d}{ext}"
            writer(out / "resumes" / name, text)
            rows.append({"id": name, "category": category, "tier": tier, "text": text})
            gold[name] = sorted(skills)

    with open(out / "resumes.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "category", "tier", "text"])
        writer.writeheader()
        writer.writerows(rows)
    (out / "labels" / "skills_gold.json").write_text(json.dumps(gold, indent=1) + "\n")
    print(f"Wrote {len(rows)} synthetic resumes to {out}")


if __name__ == "__main__":
    main()
