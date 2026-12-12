"""Objective 2: skill-extraction precision, recall and F1 against hand-labelled resumes (target F1 >= 0.80).

Gold file format: {"<resume id>": ["Python", "SQL", ...], ...}
(the sheet written by label_skills.py, with "gold" filled in, also works).

Usage:
    python scripts/evaluate_extraction.py --resumes data/sample/resumes --gold data/sample/labels/skills_gold.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

from common import ROOT, ensure_reports, load_resumes
from matcher.skills import SkillExtractor


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--resumes", default=str(ROOT / "data" / "sample" / "resumes"))
    ap.add_argument("--gold", default=str(ROOT / "data" / "sample" / "labels" / "skills_gold.json"))
    ap.add_argument("--target", type=float, default=0.80)
    args = ap.parse_args()

    raw = json.loads(open(args.gold, encoding="utf-8").read())
    gold = {k: set(v["gold"] if isinstance(v, dict) else v) for k, v in raw.items() if not k.startswith("_")}
    gold = {k: v for k, v in gold.items() if v}  # skip resumes nobody labelled yet
    df = load_resumes(args.resumes)
    df = df[df["id"].isin(gold)]
    if df.empty:
        raise SystemExit("No labelled resumes found: check that the ids in the gold file match the resume ids.")

    extractor = SkillExtractor()
    unknown = set().union(*gold.values()) - set(extractor.taxonomy.skills)
    if unknown:
        print(f"Warning: gold labels not in the taxonomy (count as misses): {sorted(unknown)}")

    tp = fp = fn = 0
    per_resume_f1, fp_counter, fn_counter = [], Counter(), Counter()
    for _, row in df.iterrows():
        pred = extractor.extract_skills(row["text"])
        g = gold[row["id"]]
        t, p_, n_ = len(pred & g), len(pred - g), len(g - pred)
        tp, fp, fn = tp + t, fp + p_, fn + n_
        per_resume_f1.append(prf(t, p_, n_)[2])
        fp_counter.update(pred - g)
        fn_counter.update(g - pred)

    p, r, f = prf(tp, fp, fn)
    macro_f1 = sum(per_resume_f1) / len(per_resume_f1)
    result = {
        "resumes": len(df), "micro_precision": round(p, 4), "micro_recall": round(r, 4),
        "micro_f1": round(f, 4), "macro_f1": round(macro_f1, 4), "target_f1": args.target,
        "target_met": f >= args.target,
        "most_common_false_positives": fp_counter.most_common(10),
        "most_common_misses": fn_counter.most_common(10),
    }
    out = ensure_reports() / "extraction_results.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"Resumes evaluated: {len(df)}")
    print(f"Precision {p:.3f} | Recall {r:.3f} | F1 {f:.3f} (macro F1 {macro_f1:.3f}) "
          f"-> target {args.target}: {'MET' if f >= args.target else 'NOT met'}")
    print("Most common false positives:", fp_counter.most_common(5))
    print("Most common misses:", fn_counter.most_common(5))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
