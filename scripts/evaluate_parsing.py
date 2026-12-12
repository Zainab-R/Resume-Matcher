"""Objective 1: share of resume files (PDF/DOCX/TXT) parsed successfully (target >= 95 %).

Usage:
    python scripts/evaluate_parsing.py --dir data/sample/resumes
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from common import ROOT, ensure_reports
from matcher.parser import SUPPORTED_EXTENSIONS, ParseError, extract_text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(ROOT / "data" / "sample" / "resumes"))
    ap.add_argument("--target", type=float, default=0.95)
    args = ap.parse_args()

    rows = []
    for path in sorted(Path(args.dir).rglob("*")):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        start = time.perf_counter()
        try:
            text = extract_text(path)
            rows.append({"file": path.name, "type": ext, "ok": True, "chars": len(text), "error": ""})
        except ParseError as exc:
            rows.append({"file": path.name, "type": ext, "ok": False, "chars": 0, "error": str(exc)})
        rows[-1]["ms"] = round(1000 * (time.perf_counter() - start), 1)
        if ext not in SUPPORTED_EXTENSIONS:
            rows[-1]["error"] = rows[-1]["error"] or "unsupported type"

    if not rows:
        raise SystemExit(f"No files found in {args.dir}")
    df = pd.DataFrame(rows)
    rate = df["ok"].mean()
    out = ensure_reports() / "parsing_results.csv"
    df.to_csv(out, index=False)

    print(f"Files: {len(df)}   parsed: {df['ok'].sum()}   success rate: {rate:.1%}  "
          f"(target {args.target:.0%}: {'MET' if rate >= args.target else 'NOT met'})")
    print(df.groupby("type")["ok"].agg(["count", "mean"]).rename(columns={"mean": "success"}).to_string())
    failed = df[~df["ok"]]
    if len(failed):
        print("\nFailures:")
        print(failed[["file", "error"]].to_string(index=False))
    print(f"\nDetails saved to {out}")


if __name__ == "__main__":
    main()
