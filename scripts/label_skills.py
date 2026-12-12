"""Create a labelling sheet for the manual skill annotation (objective 2).

Picks N resumes at random and writes a JSON file the team fills in by hand:
for every resume, list the skills that are really in it under "gold", using
the canonical names from matcher/data/skills_taxonomy.json.

By default "gold" starts empty so annotators are not influenced by the model.
--prefill copies the model's predictions in to save time (faster, but biased
towards the model: mention it in the report if you use it).

Usage:
    python scripts/label_skills.py --resumes data/processed/resumes.csv --n 50
    # edit data/labels/to_label.json, save it as data/labels/skills_gold.json
    python scripts/evaluate_extraction.py --resumes data/processed/resumes.csv --gold data/labels/skills_gold.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import ROOT, load_resumes
from matcher.skills import SkillExtractor


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--resumes", required=True, help="CSV (id,text) or folder of resume files")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--prefill", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "data" / "labels" / "to_label.json"))
    args = ap.parse_args()

    df = load_resumes(args.resumes)
    sample = df.sample(n=min(args.n, len(df)), random_state=args.seed)
    extractor = SkillExtractor()
    sheet = {
        "_instructions": ("For each resume read 'text' and list every skill it really mentions under "
                          "'gold' using canonical names (see skill_names). Delete wrong ones if prefilled."),
        "_skill_names": sorted(extractor.taxonomy.skills),
    }
    for _, row in sample.iterrows():
        predicted = sorted(extractor.extract_skills(row["text"]))
        sheet[row["id"]] = {
            "category": row.get("category", ""),
            "gold": predicted if args.prefill else [],
            "text": row["text"][:6000],
        }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(sheet, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Labelling sheet with {len(sample)} resumes written to {out}")


if __name__ == "__main__":
    main()
