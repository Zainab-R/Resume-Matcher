"""Learn term and skill IDF from a reference resume corpus.

Writes matcher/data/term_idf.json and matcher/data/skill_idf.json. The engine
uses them so a match score means the same thing in single-match and ranking
mode. Only document frequencies are stored, never resume text.

Usage:
    python scripts/build_idf.py --resumes data/processed/resumes.csv
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter

from common import ROOT, load_resumes
from matcher.engine import MatchConfig, MatchEngine


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--resumes", required=True, help="CSV (id,text) or folder of resume files")
    ap.add_argument("--min-df", type=int, default=2, help="drop terms seen in fewer resumes (keeps the file small)")
    args = ap.parse_args()

    df = load_resumes(args.resumes)
    engine = MatchEngine(MatchConfig(use_sbert=False, use_fixed_idf=False, use_skill_idf=False))
    term_df, skill_df = Counter(), Counter()
    for doc_id, text in zip(df["id"], df["text"]):
        prepared = engine.prepare_resume(text, doc_id)
        term_df.update(set(prepared.tokens.split()))
        skill_df.update(set(prepared.skills))

    n = len(df)
    idf = lambda d: round(math.log((n + 1) / (d + 1)) + 1.0, 4)  # noqa: E731  (same formula as scikit-learn)
    data_dir = ROOT / "matcher" / "data"
    term = {"n_docs": n, "default": idf(1),
            "idf": {t: idf(d) for t, d in sorted(term_df.items()) if d >= args.min_df}}
    skill = {"n_docs": n, "idf": {s: idf(d) for s, d in sorted(skill_df.items())} | {"__default__": idf(0)}}
    (data_dir / "term_idf.json").write_text(json.dumps(term, separators=(",", ":")))
    (data_dir / "skill_idf.json").write_text(json.dumps(skill, indent=1))
    print(f"{n} resumes -> {len(term['idf'])} terms, {len(skill_df)} skills. Saved to {data_dir}")


if __name__ == "__main__":
    main()
