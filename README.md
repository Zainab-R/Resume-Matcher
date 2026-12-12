# Automated Skill and Resume Matching Engine

AI semester project, Artificial Intelligence (BSCS-F24-A), Air University Multan.
Team: Zainab Rehman (243522), Ayesha Zafar (243552), Hooria Sajjad Khan (243590).

The engine reads a resume and a job description, extracts the skills from both with NLP,
and returns a **match score (0–100 %)**, a **ranked candidate list** and a
**skill-gap report** (matched / missing / related skills). It is a decision-support tool:
a recruiter reviews every candidate.

```
 resume.pdf/.docx/.txt          job description
        │                              │
   [1] parser.py  ── text extraction (pypdf, python-docx) ─────────────┐
        │                                                              │
   [2] preprocess.py ── fix encoding, clean, anonymise (e-mail, phone, │
        │               gender, age...), tokenise, stop-words, lemmas  │
        │                                                              │
   [3] skills.py ── spaCy EntityRuler (rule-based NER) over a 189-skill│
        │           taxonomy with 800+ synonyms ("ML" = "machine       │
        │           learning" = "predictive modeling"); splits the job │
        │           into required vs nice-to-have skills ◄─────────────┘
        │
   [4] encoders.py ── TF-IDF vectors (baseline) + Sentence-BERT embeddings
        │
   [5] engine.py ── score = 0.40·skill match + 0.30·SBERT cosine + 0.30·TF-IDF cosine
        │            skill match = coverage^0.5 × focus^0.5 (IDF-weighted)
        │
   [6] report.py / app.py ── score, ranking, skill-gap report, Streamlit UI
```

**AI concepts used** (for the course requirement):

| Concept | Where |
|---|---|
| NLP: named-entity recognition, lemmatisation, stop-words | `skills.py` (spaCy EntityRuler over the skill taxonomy), `preprocess.py` |
| Vector-space information retrieval (TF-IDF, cosine similarity) | `encoders.py` |
| Deep learning: pre-trained transformer sentence embeddings (Sentence-BERT) | `encoders.py` |
| Prediction / search: score and rank every candidate for a job (best-first) | `engine.py` |
| Knowledge representation: skill taxonomy with synonyms and related-skill groups | `matcher/data/skills_taxonomy.json` |
| Evaluation against baselines (Precision@K, MAP, F1) | `scripts/evaluate_*.py` |

It is a ranking (retrieval) system, not a trained classifier: Sentence-BERT is used
pre-trained, and the score weights are set by hand, not learned.

## 1. Setup

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional: small CPU-only PyTorch
pip install -r requirements.txt
python scripts/make_sample_data.py     # 64 synthetic demo resumes (PDF/DOCX/TXT)
python -m pytest -q                    # 22 tests should pass
```

No spaCy model download is needed (the skill NER is rule-based and the lemmatiser uses
`spacy-lookups-data`). Sentence-BERT (`all-MiniLM-L6-v2`, ~90 MB) downloads from Hugging
Face on first use. Without internet or without `sentence-transformers`, the engine still
runs and simply turns the semantic component off.

## 2. Run it

**Web app (demo):**
```bash
streamlit run app.py
```
Three tabs: *Match one resume* (score + gap report, downloadable), *Rank candidates*
(upload many resumes, table + CSV), *Skill extractor* (highlights recognised skills: good
for explaining the NLP part in the presentation).

**Command line:**
```bash
python -m matcher data/jobs/data_scientist.txt my_resume.pdf            # gap report
python -m matcher data/jobs/qa_engineer.txt resumes/*.pdf --json        # ranking as JSON
```

**From Python / Colab:** see `notebooks/walkthrough.ipynb`.

## 3. Data

Two public Kaggle datasets are used. They are kept in `data/raw/` (not committed):

| Dataset | Use | Notes |
|---|---|---|
| [Resume Dataset](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset) (`Resume.csv`, 2,484 resumes, 24 categories) | **IDF statistics** (`build_idf.py`) | a separate corpus, so the ranking test set is never used to fit anything |
| [Resume Dataset](https://www.kaggle.com/datasets/gauravduttakiit/resume-dataset) (`UpdatedResumeDataSet.csv`, 962 rows, 25 mostly-IT categories) | **ranking evaluation**, skill labelling | 962 rows but only **161 unique resumes**: the rest are duplicates. `prepare_kaggle.py` removes them; keeping them would inflate Precision@K |

```bash
mkdir -p data/raw && cd data/raw
# Resume.csv: downloadable without a Kaggle login
curl -L -o resume.zip https://www.kaggle.com/api/v1/datasets/download/snehaanbhawal/resume-dataset
unzip -j resume.zip Resume/Resume.csv && rm resume.zip
# UpdatedResumeDataSet.csv: Kaggle requires a login for this one. Either download it from the
# Kaggle page, or use the Hugging Face mirror below. Check the hash so you know it is the same file:
curl -L -o UpdatedResumeDataSet.csv https://huggingface.co/datasets/brackozi/Resume/resolve/main/UpdatedResumeDataSet.csv
sha256sum UpdatedResumeDataSet.csv   # 5c07cb96644e62c1e91e0f7c74118eb63a6a742b0c84f96c76beb2b8688a2ff1
cd ../..

python scripts/prepare_kaggle.py --input data/raw/UpdatedResumeDataSet.csv --out data/processed/resumes.csv
python scripts/prepare_kaggle.py --input data/raw/Resume.csv --out data/processed/idf_corpus.csv
python scripts/build_idf.py --resumes data/processed/idf_corpus.csv
```

The script also repairs the broken characters in these files ("NaÃ¯ve" → "Naïve").
`data/jobs/` holds 14 job descriptions, one per IT category; `jobs_index.json` says
which resume categories count as relevant for each.

**Skill vocabulary.** `matcher/data/skills_taxonomy.json` is a curated IT skill list with
synonyms and "related" groups (React ~ Angular ~ Vue). To add ESCO or O*NET:
```bash
python scripts/import_skills.py --esco skills_en.csv --collection ictSkillsCollection_en.csv
python scripts/import_skills.py --onet "Technology Skills.txt"
```

## 4. Evaluation (one script per proposal objective)

| Objective | Target | Script | Result so far |
|---|---|---|---|
| 1. Parse resumes | ≥ 95 % of files | `evaluate_parsing.py --dir <folder of resumes>` | 100 % (64/64 synthetic PDF/DOCX/TXT files) |
| 2. Skill extraction | F1 ≥ 0.80 on 50 hand-labelled resumes | `label_skills.py` → label by hand → `evaluate_extraction.py` | **to do**: the sheet of 50 real resumes is ready in `data/labels/to_label.json`; the team must fill in the labels (0.99 on synthetic data is only a self-check) |
| 3. Ranking | Precision@5 ≥ 0.75 and beat keyword baseline | `evaluate_ranking.py --resumes data/processed/resumes.csv` | **met**: 0.89 on 161 real Kaggle resumes, 13 jobs (keyword baseline 0.60). **Not** better than the TF-IDF baseline (also 0.89), see below |
| 4. Response time | < 5 s per resume | `evaluate_ranking.py` (prints it) | **met**: mean 1.3 s, max 3.2 s with SBERT on CPU; ~8 ms without SBERT |

Outputs go to `reports/`: `ranking_summary_sbert.csv` / `_nosbert.csv` (plus `ranking_per_job_*.csv`
and `ranking_precision_*.png`). The un-suffixed files are whatever ran last.

**Ranking results on the real Kaggle data** (161 unique resumes, 13 jobs; IDF learned from the
separate `Resume.csv`, so nothing is fitted on the test set):

| Method | P@5 | P@10 | MAP |
|---|---|---|---|
| keyword overlap (plain baseline) | 0.600 | 0.377 | 0.543 |
| TF-IDF on raw keywords (baseline) | **0.892** | **0.623** | **0.890** |
| TF-IDF on skill-normalised text | 0.800 | 0.554 | 0.804 |
| skill match only | 0.815 | 0.531 | 0.787 |
| Sentence-BERT only | 0.708 | 0.492 | 0.693 |
| hybrid without SBERT (skills + TF-IDF) | 0.846 | 0.546 | 0.811 |
| **hybrid (skills + SBERT + TF-IDF)** | **0.892** | 0.538 | 0.827 |

How to read this honestly in the report:
- The hybrid clearly beats plain keyword matching (+19 relevant resumes in the 13 top-5 lists).
- It does **not** beat the raw TF-IDF baseline: same P@5, lower P@10 and MAP. Say so. With
  161 resumes and 13 jobs, differences under ~0.05 are within noise. The hybrid's real
  advantage is that it explains itself (matched / missing / related skills, gap report);
  TF-IDF gives a bare number.
- Sentence-BERT alone is the weakest AI method here (0.71): a general-purpose sentence model
  does not separate IT sub-fields well. Inside the hybrid it still helps (0.846 → 0.892 P@5).
- The weights (0.40 / 0.30 / 0.30) were **not** tuned on this test set. Tuning them here to beat
  TF-IDF would make the number meaningless; tune on a different split if you want to try.
- An earlier run reported 0.877 without SBERT. That used IDF learned from these same 161
  resumes (mild leakage). With IDF from `Resume.csv` it is 0.846.
- Category labels are only a proxy for relevance (a "Python Developer" resume might suit
  the Data Scientist job). Add a few manual relevance judgements if time allows.
- Some categories have fewer than 5 resumes (e.g. Web Designing has 4), which caps P@5 for that job.

**Objective 2 step by step:**
```bash
python scripts/label_skills.py --resumes data/processed/resumes.csv --n 50
# open data/labels/to_label.json; for each resume fill "gold" with the skills really in it
# (canonical names are listed at the top of the file); save as data/labels/skills_gold.json
python scripts/evaluate_extraction.py --resumes data/processed/resumes.csv --gold data/labels/skills_gold.json
```
Split the 50 resumes between the three of you and have each person double-check ~10 of
someone else's to report agreement. The script lists the most common false positives and
misses: add the misses as synonyms to the taxonomy and re-run (but report the first number
too, or keep 20 resumes aside that you never tune on).

## 5. How the score works

* **Skill match**: a mix of
  * *coverage*: how many of the job's skills the resume has. Required skills weigh 1,
    nice-to-have 0.5, soft skills half. Rare skills (Solidity) weigh more than common ones (SQL, Git), using
    IDF over resumes. A related skill earns half credit (Angular when React is asked for). A skill
    mentioned several times earns more than one mentioned once.
  * *focus*: how much of the resume is about this job, so a generalist listing 40
    technologies does not outrank a specialist. Adding focus raised skill-only
    P@5 from 0.66 to 0.82 on the Kaggle data.
* **Semantic**: Sentence-BERT cosine between resume and job (long resumes are split into
  120-word chunks and averaged).
* **TF-IDF**: cosine on lemmatised text where every skill synonym is replaced by one token,
  using IDF learned once from the 2,481 `Resume.csv` resumes (`matcher/data/term_idf.json`), so a
  score means the same in single-match and ranking mode. Rebuild it with
  `python scripts/build_idf.py --resumes data/processed/idf_corpus.csv`.
* Components missing for a pair (e.g. SBERT not installed) are dropped and the weights
  re-normalised. Weights can be changed in the app sidebar or in `MatchConfig`.
* Verdict bands (Strong ≥ 60, Good ≥ 40, Partial ≥ 20) were set from the Kaggle run: resumes of
  the right category had a median score of 41, other categories 2.

## 6. Ethics

* Before scoring, `anonymize()` removes e-mails, phone numbers, links and lines such as
  gender, date of birth, age, religion, marital status, nationality and CNIC. A unit test
  (`test_sensitive_attributes_do_not_change_score`) checks that adding these lines leaves
  the score unchanged.
* Names are not used in scoring. Only public, anonymised datasets are used.
* Every screen says the output is decision support, not an automated hiring decision.

## 7. Project structure and owners (from the proposal timeline)

```
matcher/parser.py, preprocess.py   text extraction and cleaning          Zainab
matcher/skills.py, data/*.json     skill NER, taxonomy, job requirements Ayesha
matcher/encoders.py, engine.py,    vectors, matching, ranking            Hooria
        baselines.py, report.py
app.py                             Streamlit interface                   Zainab, Ayesha
scripts/evaluate_*.py, label_skills.py   evaluation                      all
scripts/prepare_kaggle.py, build_idf.py, import_skills.py, make_sample_data.py
tests/test_matcher.py              22 unit tests
notebooks/walkthrough.ipynb        Colab / Jupyter demo
data/jobs/                         14 job descriptions + relevance index
data/sample/                       synthetic demo resumes (not for reported results)
reports/                           evaluation outputs
```

## 8. Limitations

* Skills missing from the taxonomy are missed (import ESCO/O*NET, add synonyms).
* Scanned (image) PDFs and non-English resumes are out of scope; scanned PDFs return a clear error.
* Two-column PDF layouts can come out in a mixed order. Skills are still found, but sentences may mix.
* "Required vs nice-to-have" relies on headings and cues such as "is a plus".
* Category labels in Kaggle data are noisy, and the datasets have category imbalance (possible bias).
* Some design choices (e.g. adding *focus*, the verdict bands) were made while looking at
  results on the 161 Kaggle resumes, so those numbers are slightly optimistic.
* Relevance is judged by category label only (a "Python Developer" resume may suit the Data
  Scientist job), and some categories have fewer than 5 resumes (Web Designing has 4), which caps P@5.

## References

* Reimers, N. & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP.
* ESCO (European Skills, Competences, Qualifications and Occupations) classification, European Commission.
* O*NET Database, U.S. Department of Labor.
* Kaggle Resume Datasets: snehaanbhawal/resume-dataset and gauravduttakiit/resume-dataset.
* spaCy and scikit-learn documentation.
