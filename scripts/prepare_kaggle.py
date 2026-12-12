"""Convert a Kaggle resume CSV into data/processed/resumes.csv (id, category, text).

Works with both common Kaggle resume datasets:
  * "Resume Dataset" (snehaanbhawal)  - Resume.csv: ID, Resume_str, Resume_html, Category (~2.4k resumes)
  * "UpdatedResumeDataSet" (gauravduttakiit) - Category, Resume (962 rows, mostly IT roles)

Exact duplicate resumes are removed: UpdatedResumeDataSet repeats many resumes,
and duplicates would inflate Precision@K.

Usage:
    python scripts/prepare_kaggle.py --input ~/Downloads/Resume.csv
    python scripts/prepare_kaggle.py --input UpdatedResumeDataSet.csv --it-only
"""
from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import pandas as pd

from common import ROOT
from matcher.preprocess import normalize_text

TEXT_COLUMNS = ["Resume_str", "Resume", "resume_text", "resume", "text", "Text"]
CATEGORY_COLUMNS = ["Category", "category", "label", "Label", "job_category"]
ID_COLUMNS = ["ID", "id", "Id"]
IT_CATEGORIES = {
    "data science", "java developer", "python developer", "devops engineer", "web designing",
    "testing", "automation testing", "network security engineer", "database", "hadoop",
    "etl developer", "dotnet developer", "blockchain", "sap developer", "information-technology",
    "business analyst", "engineering",
}


def pick(columns, candidates, what):
    for c in candidates:
        if c in columns:
            return c
    raise SystemExit(f"Could not find a {what} column. Columns are: {list(columns)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="Kaggle CSV file")
    ap.add_argument("--out", default=str(ROOT / "data" / "processed" / "resumes.csv"))
    ap.add_argument("--it-only", action="store_true", help="keep only IT / CS categories")
    ap.add_argument("--min-chars", type=int, default=200, help="drop near-empty resumes")
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    text_col = pick(df.columns, TEXT_COLUMNS, "resume text")
    cat_col = pick(df.columns, CATEGORY_COLUMNS, "category")
    id_col = next((c for c in ID_COLUMNS if c in df.columns), None)

    out = pd.DataFrame({
        "id": df[id_col].astype(str) if id_col else [f"kaggle_{i:05d}" for i in range(len(df))],
        "category": df[cat_col].astype(str).str.strip(),
        "text": df[text_col].fillna("").astype(str).map(normalize_text),
    })
    n0 = len(out)
    out = out[out["text"].str.len() >= args.min_chars]
    key = out["text"].str.lower().map(lambda t: hashlib.md5(re.sub(r"\W+", "", t).encode()).hexdigest())
    out = out[~key.duplicated()]
    if args.it_only:
        out = out[out["category"].str.lower().isin(IT_CATEGORIES)]

    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest, index=False)
    print(f"{n0} rows read, {len(out)} kept (duplicates/empty removed{', IT only' if args.it_only else ''}).")
    print(out["category"].value_counts().to_string())
    print(f"Saved to {dest}")


if __name__ == "__main__":
    main()
