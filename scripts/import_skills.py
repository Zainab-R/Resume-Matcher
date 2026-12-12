"""Extend the skill taxonomy with ESCO or O*NET skill lists.

ESCO  (https://esco.ec.europa.eu/en/use-esco/download, choose CSV, English):
    python scripts/import_skills.py --esco skills_en.csv --collection ictSkillsCollection_en.csv
    (--collection keeps only the ICT skills; without it all ~14k ESCO skills are imported)

O*NET (https://www.onetcenter.org/database.html, "Technology Skills.txt"):
    python scripts/import_skills.py --onet "Technology Skills.txt"

Writes matcher/data/extra_esco.json or extra_onet.json, which SkillExtractor loads
automatically. Labels already in the curated taxonomy are skipped, and long
labels (more than --max-words) are dropped because they almost never appear
verbatim in resumes. Re-run evaluate_extraction.py afterwards: a bigger list
raises recall but can lower precision.
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from common import ROOT
from matcher.skills import SkillTaxonomy

DATA = ROOT / "matcher" / "data"


def clean_label(label: str) -> str:
    return " ".join(str(label).replace(" ", " ").split()).strip().lower()


def from_esco(path: str, collection: str | None, max_words: int) -> list[dict]:
    df = pd.read_csv(path, dtype=str).fillna("")
    if collection:
        keep = set(pd.read_csv(collection, dtype=str)["conceptUri"])
        df = df[df["conceptUri"].isin(keep)]
    rows = []
    for _, r in df.iterrows():
        labels = [r["preferredLabel"]] + [a for a in r.get("altLabels", "").split("\n") if a]
        rows.append({"name": r["preferredLabel"].strip(), "labels": labels,
                     "type": "technical" if r.get("skillType", "") == "knowledge" or collection else "soft",
                     "category": "ESCO"})
    return _finish(rows, max_words)


def from_onet(path: str, max_words: int) -> list[dict]:
    df = pd.read_csv(path, sep="\t", dtype=str).fillna("")
    rows = [{"name": ex.strip(), "labels": [ex], "type": "technical", "category": f"O*NET: {cat}"}
            for ex, cat in df[["Example", "Commodity Title"]].drop_duplicates("Example").itertuples(index=False)]
    return _finish(rows, max_words)


def _finish(rows: list[dict], max_words: int) -> list[dict]:
    curated = SkillTaxonomy.load([DATA / "skills_taxonomy.json"])
    owner = {a: name for name, aliases in curated.aliases.items() for a in aliases}
    out, seen = [], set()
    for r in rows:
        labels = [clean_label(x) for x in r["labels"]]
        # If the concept is already in the curated list (e.g. ESCO "use Python" has the
        # alt label "python"), its new labels become synonyms of the curated skill.
        name = next((owner[x] for x in labels if x in owner), r["name"])
        aliases = []
        for label in labels:
            if 2 <= len(label) and len(label.split()) <= max_words and label not in owner and label not in seen:
                aliases.append(label)
                seen.add(label)
        if aliases:
            out.append({"name": name, "type": r["type"], "category": r["category"], "group": "",
                        "aliases": aliases})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--esco", help="ESCO skills_en.csv")
    src.add_argument("--onet", help='O*NET "Technology Skills.txt"')
    ap.add_argument("--collection", help="ESCO collection CSV to filter by (e.g. ictSkillsCollection_en.csv)")
    ap.add_argument("--max-words", type=int, default=4)
    args = ap.parse_args()

    skills = from_esco(args.esco, args.collection, args.max_words) if args.esco else from_onet(args.onet, args.max_words)
    name = "extra_esco.json" if args.esco else "extra_onet.json"
    payload = {"version": "1.0", "description": f"Imported by scripts/import_skills.py", "skills": skills}
    (DATA / name).write_text(json.dumps(payload, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"Imported {len(skills)} new skills -> {DATA / name}")
    print("Delete that file to go back to the curated taxonomy only.")


if __name__ == "__main__":
    main()
