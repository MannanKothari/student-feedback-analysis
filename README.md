# Student Feedback Analysis System

A small Streamlit dashboard for the college subject **AI in Cybersecurity**. Teachers upload student-feedback
files exported from the college portal (Excel, CSV or PDF) and get ratings statistics, VADER sentiment analysis,
recurring feedback themes, rule-based improvement suggestions and a downloadable PDF report.

> **Honest AI statement.** This project does **not** train a machine-learning model and does **not** use
> generative AI / LLMs. The "AI" is (1) the pre-built **VADER** lexicon/rule sentiment model, (2) classic NLP
> (stop-word removal, keyword frequency, keyword-based theme detection) and (3) a transparent
> **rule-based expert system** for recommendations. The app shows this itself in the
> *AI Analysis & Model Information* tab.

## Features

| Requirement | Where |
|---|---|
| Extract data from Excel / PDF (and CSV) | `read_raw_tables`, `tidy_table`, `combine_tables` |
| Detect faculty, rating and comment columns | `detect_columns` (sidebar lets you correct it) |
| "All Faculty" overview + faculty dropdown | *Select view* box on the dashboard |
| Rating stats, sentiment, interactive charts, themes | Plotly charts in the tabs |
| Findings, strengths, weaknesses, suggestions | `generate_insights` (each suggestion shows the rule that fired) |
| PDF report download | `build_faculty_report`, `build_overview_report` (ReportLab) |

## Project files

```
app.py            the whole application
sample_data.py    fictional demo data + writes sample_feedback.xlsx / .csv / .pdf
requirements.txt  Python packages
.streamlit/config.toml   light theme (good contrast)
sample_feedback.*        ready-made demo files to upload
```

## Setup

Python 3.10 or newer is recommended.

```bash
python -m venv venv
# Windows:  venv\Scripts\activate        macOS/Linux:  source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501.

## How to use

1. Upload a feedback file in the sidebar (or tick **Use fictional sample data**). To demo the upload path,
   use `sample_feedback.xlsx` or `sample_feedback.pdf` (run `python sample_data.py` to recreate them).
2. Check **2. Check detected columns** in the sidebar. Fix the faculty, comment or rating columns if the guess is wrong.
3. Choose **All Faculty** or a single teacher in *Select view*.
4. Explore the tabs and press **Download PDF report**.

### Expected file layout

One row per student response, with a header row. Typical columns:

| Faculty Name | Subject | Subject Knowledge | Teaching Clarity | ... | Overall Rating | Comments |
|---|---|---|---|---|---|---|

* Title rows above the header, several sheets, merged faculty cells (blank = same as above row) and header rows repeated on every PDF page are handled.
* **Summary reports** (one row per faculty/subject/division holding *average* scores, plus a "Filled By" count, like the DSCE
  portal report) are supported: the app detects the respondents column and weights averages by it. Such files contain no
  individual answers or comments, so rating spread and sentiment analysis are not available for them. Put the faculty name in
  a column (see `converted_DSCE_4th_Sem_Feedback_2024-25.pdf` for the layout) - names that only appear in a banner row above the
  table are not detected.
* Ratings can be numbers (`4`, `4.5`, `4/5`, scale 1-5 or 1-10) or words (`Excellent`, `Good`, `Average`, `Poor`...). All are converted to a **10-point scale** (a 1-5 file is doubled; results are always shown out of 10).
* PDFs must be **text-based** (selectable text). Scanned images need OCR, which is not included - export Excel from the portal instead.
* If several sheets/files have different columns, the biggest table is used and the others are listed as skipped.

## AI / NLP techniques used

| Technique | Type | What it does |
|---|---|---|
| **VADER** (`vaderSentiment`) | Pre-built lexicon + rules (no training here) | Compound score -1...+1; Positive if >= 0.05, Negative if <= -0.05, else Neutral |
| Domain lexicon extension | Hand-assigned word scores | Adds words VADER lacks, e.g. *outdated*, *rushed*, *approachable* (listed in the app) |
| Keyword extraction | Stop-word removal + document frequency | Top words and two-word phrases |
| Theme detection | Regex keyword lexicon (12 themes) | Finds topics such as clarity, pace, labs, punctuality; each comment is split into clauses so "great labs but too fast" scores the two parts separately |
| Recommendation engine | IF-THEN rules (R1-R9) | Uses rating averages, negative-comment share and negative themes; each suggestion lists the rule that triggered it |

All thresholds are named constants at the top of `app.py` (e.g. `WEAK_MAX = 7.0`, `NEG_SHARE_HIGH = 0.30`), so
they are easy to explain and change.

## Limitations (mention these in your viva)

* VADER works on **English** text only; sarcasm, slang and spelling mistakes can mislead it.
* Themes depend on the keyword lists; unusual wording will not be matched.
* Rules and thresholds are sensible defaults, not values learned from data.
* Small samples (fewer than 5 responses) give unreliable results - the app warns about this.
* Automatic column detection is a heuristic - always glance at the detected columns.

## Sample data

All names, ratings and comments in `sample_data.py` are fictional. Six invented teachers have deliberately different
profiles (a strong all-rounder, a teacher with late classes, one with unclear explanations and so on) so every part of
the dashboard has something to show.

## Troubleshooting

* *"No table or readable text found"* - the PDF is probably a scanned image; use the Excel export.
* *Wrong faculty or rating columns* - change them in the sidebar section 2.
* *Sentiment looks odd* - check that the comments are in English and the comments column is the right one.
* *Charts look dark/low contrast* - the app expects the light theme in `.streamlit/config.toml`; run `streamlit run app.py` from this folder.
