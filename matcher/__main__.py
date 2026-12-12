"""Command line:  python -m matcher JOB_FILE RESUME [RESUME ...] [--json] [--no-sbert]

One resume  -> full skill-gap report.
Several     -> ranked table.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

from . import MatchConfig, MatchEngine, ParseError, extract_text, gap_report_markdown, verdict


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m matcher", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job", help="job description file (PDF/DOCX/TXT)")
    ap.add_argument("resumes", nargs="+", help="resume files (PDF/DOCX/TXT)")
    ap.add_argument("--json", action="store_true", help="print JSON instead of text")
    ap.add_argument("--no-sbert", action="store_true", help="skip Sentence-BERT")
    args = ap.parse_args(argv)

    engine = MatchEngine(MatchConfig(use_sbert=not args.no_sbert))
    job_text = extract_text(args.job)
    texts = []
    for path in args.resumes:
        try:
            texts.append((path, extract_text(path)))
        except ParseError as exc:
            print(f"skipped {path}: {exc}", file=sys.stderr)
    if not texts:
        return 1

    results = engine.rank(texts, job_text) if len(texts) > 1 else [engine.match(texts[0][1], job_text, texts[0][0])]
    if args.json:
        print(json.dumps([asdict(r) for r in results], indent=2))
    elif len(results) == 1:
        print(gap_report_markdown(results[0], engine.prepare_job(job_text)))
    else:
        print(f"{'#':>3}  {'score':>6}  {'verdict':<14} candidate")
        for r in results:
            print(f"{r.rank:>3}  {r.score:>6.1f}  {verdict(r.score):<14} {r.candidate_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
