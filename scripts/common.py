"""Helpers shared by the scripts: loading resumes from a CSV or a folder of files."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcher.parser import SUPPORTED_EXTENSIONS, ParseError, extract_text  # noqa: E402

REPORTS = ROOT / "reports"


def load_resumes(source: str | Path) -> pd.DataFrame:
    """Return a DataFrame with columns id, text and (if known) category.

    ``source`` is either a CSV (columns id/text/category, as written by
    prepare_kaggle.py or make_sample_data.py) or a folder of PDF/DOCX/TXT files.
    """
    source = Path(source)
    if source.is_dir():
        rows = []
        for path in sorted(source.iterdir()):
            if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            try:
                rows.append({"id": path.name, "text": extract_text(path)})
            except ParseError as exc:
                print(f"  skipped {path.name}: {exc}")
        return pd.DataFrame(rows)
    df = pd.read_csv(source)
    missing = {"id", "text"} - set(df.columns)
    if missing:
        raise SystemExit(f"{source} must have columns id and text (missing {missing}). "
                         "Run scripts/prepare_kaggle.py first.")
    df["id"] = df["id"].astype(str)
    df["text"] = df["text"].fillna("").astype(str)
    return df


def ensure_reports() -> Path:
    REPORTS.mkdir(exist_ok=True)
    return REPORTS
