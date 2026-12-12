"""Objectives 3 & 4: ranking quality (Precision@K) against keyword baselines, and response time.

For every job description in data/jobs/jobs_index.json whose category exists in
the resume set, all resumes are ranked and a resume counts as relevant when its
category label matches the job. Methods compared:

  keyword      - share of job keywords found verbatim in the resume (plain baseline)
  tfidf        - TF-IDF cosine on raw keywords (baseline)
  tfidf_norm   - TF-IDF on skill-normalised, lemmatised text (synonyms merged)
  skills       - weighted skill-overlap score only
  sbert        - Sentence-BERT cosine only (needs sentence-transformers)
  hybrid       - the engine's final score (skills + SBERT + TF-IDF)

Usage:
    python scripts/evaluate_ranking.py --resumes data/sample/resumes.csv
    python scripts/evaluate_ranking.py --resumes data/processed/resumes.csv --no-sbert
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from common import ROOT, ensure_reports, load_resumes
from matcher.baselines import keyword_overlap_scores, tfidf_keyword_scores
from matcher.engine import MatchConfig, MatchEngine


def precision_at_k(ranked_relevance: list[bool], k: int) -> float:
    return sum(ranked_relevance[:k]) / k


def average_precision(ranked_relevance: list[bool]) -> float:
    hits, total = 0, 0.0
    for i, rel in enumerate(ranked_relevance, 1):
        if rel:
            hits += 1
            total += hits / i
    return total / hits if hits else 0.0


def norm_cat(c: str) -> str:
    return str(c).strip().lower()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--resumes", default=str(ROOT / "data" / "sample" / "resumes.csv"),
                    help="CSV with id, text, category")
    ap.add_argument("--jobs-dir", default=str(ROOT / "data" / "jobs"))
    ap.add_argument("--k", type=int, nargs="+", default=[5, 10])
    ap.add_argument("--no-sbert", action="store_true", help="skip Sentence-BERT")
    ap.add_argument("--timing-samples", type=int, default=20)
    args = ap.parse_args()

    df = load_resumes(args.resumes)
    if "category" not in df.columns:
        raise SystemExit("The resume CSV needs a 'category' column to judge relevance.")
    jobs_dir = ROOT / args.jobs_dir  # an absolute path (also C:\... on Windows) replaces ROOT
    index = json.loads(open(f"{jobs_dir}/jobs_index.json", encoding="utf-8").read())
    present = {norm_cat(c) for c in df["category"]}
    jobs = {f: cats for f, cats in index.items() if any(norm_cat(c) in present for c in cats)}
    if not jobs:
        raise SystemExit("None of the job categories in jobs_index.json occur in the resume set.")

    engine = MatchEngine(MatchConfig(use_sbert=not args.no_sbert))
    has_sbert = engine.semantic_method == "sbert"
    print(f"{len(df)} resumes, {len(jobs)} jobs, semantic model: {engine.semantic_method}")

    t0 = time.perf_counter()
    prepared = [engine.prepare_resume(t, i) for i, t in zip(df["id"], df["text"])]
    prep_ms = 1000 * (time.perf_counter() - t0) / len(df)
    texts = df["text"].tolist()
    categories = df["category"].map(norm_cat).tolist()

    methods = ["keyword", "tfidf", "tfidf_norm", "skills"] + (["sbert"] if has_sbert else []) + ["hybrid"]
    rows = []
    for job_file, cats in jobs.items():
        job_text = open(f"{jobs_dir}/{job_file}", encoding="utf-8").read()
        relevant = np.array([c in {norm_cat(x) for x in cats} for c in categories])
        job = engine.prepare_job(job_text, job_file)
        results = {r.candidate_id: r for r in engine.rank_prepared(prepared, job)}
        ordered = [results[i] for i in df["id"]]
        scores = {
            "keyword": keyword_overlap_scores(job_text, texts),
            "tfidf": tfidf_keyword_scores(job_text, texts),
            "tfidf_norm": np.array([r.tfidf_score for r in ordered]),
            "skills": np.array([r.skill_score or 0.0 for r in ordered]),
            "hybrid": np.array([r.score for r in ordered]),
        }
        if has_sbert:
            scores["sbert"] = np.array([r.semantic_score for r in ordered])
        for method in methods:
            order = np.argsort(-scores[method], kind="stable")
            rel = relevant[order].tolist()
            row = {"job": job_file, "method": method, "relevant_total": int(relevant.sum()),
                   "AP": average_precision(rel)}
            for k in args.k:
                row[f"P@{k}"] = precision_at_k(rel, k)
            rows.append(row)

    res = pd.DataFrame(rows)
    summary = res.groupby("method")[[f"P@{k}" for k in args.k] + ["AP"]].mean().reindex(methods)
    summary = summary.rename(columns={"AP": "MAP"})

    # Response time in single-match mode: parse-free text -> score, one resume at a time.
    sample = df.sample(n=min(args.timing_samples, len(df)), random_state=0)
    job_text = open(f"{jobs_dir}/{next(iter(jobs))}", encoding="utf-8").read()
    times = []
    for text in sample["text"]:
        start = time.perf_counter()
        engine.match(text, job_text)
        times.append(1000 * (time.perf_counter() - start))

    reports = ensure_reports()
    res.to_csv(reports / "ranking_per_job.csv", index=False)
    summary.to_csv(reports / "ranking_summary.csv")
    _plot(summary, args.k[0], reports / "ranking_precision.png")

    k0 = f"P@{args.k[0]}"
    p5 = summary.loc["hybrid", k0]
    print("\nMean over jobs:")
    print(summary.round(3).to_string())
    print(f"\nHybrid {k0} = {p5:.3f} (target 0.75: {'MET' if p5 >= 0.75 else 'NOT met'})")
    for base in ("keyword", "tfidf"):
        diff = p5 - summary.loc[base, k0]
        print(f"  vs {base:<8} baseline: {diff:+.3f}  "
              f"({diff * len(jobs) * args.k[0]:+.0f} relevant resumes in the top-{args.k[0]} lists, over {len(jobs)} jobs)")
    print(f"Response time per resume (single match): mean {np.mean(times):.0f} ms, "
          f"max {np.max(times):.0f} ms (target < 5000 ms)")
    print(f"Batch mode: {prep_ms:.1f} ms/resume preprocessing")
    print(f"Saved: {reports / 'ranking_summary.csv'}, ranking_per_job.csv, ranking_precision.png")


def _plot(summary: pd.DataFrame, k: int, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    values = summary[f"P@{k}"]
    colors = ["#9aa5b1" if m in ("keyword", "tfidf") else "#2f6fbd" for m in values.index]
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
    bars = ax.bar(values.index, values.values, color=colors)
    ax.axhline(0.75, color="#c0392b", linestyle="--", linewidth=1)
    ax.text(-0.45, 0.76, "target 0.75", color="#c0392b", ha="left", va="bottom", fontsize=8)
    ax.bar_label(bars, fmt="%.2f", fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel(f"Precision@{k}")
    ax.set_title(f"Ranking quality: baselines (grey) vs. AI methods (blue)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
