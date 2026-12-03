"""
Student Feedback Analysis System
================================
College project - "AI in Cybersecurity"

Upload student-feedback exports (Excel / CSV / PDF) from a college portal and get:
  * automatic extraction of faculty names, rating columns and written comments
  * rating statistics and interactive Plotly charts
  * VADER sentiment analysis of the comments (compound score + Positive/Neutral/Negative)
  * keyword extraction and theme detection (NLP)
  * a transparent RULE-BASED recommendation engine
  * a downloadable PDF report (ReportLab)

HONESTY NOTE: no machine-learning model is trained here and no generative AI / LLM is used.
VADER is a pre-built lexicon + rule model; themes and recommendations are hand-written rules.
See the "AI Analysis & Model Information" tab inside the app.

Run with:   streamlit run app.py
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import html
import io
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from reportlab.graphics.charts.barcharts import HorizontalBarChart, VerticalBarChart
from reportlab.graphics.shapes import Drawing
from reportlab.lib import colors as rl_colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# =====================================================================================
# 1. CONSTANTS  (every threshold used by the rule engine lives here, so it is explainable)
# =====================================================================================
APP_TITLE = "Student Feedback Analysis System"

PRIMARY, INK, MUTED = "#3B5BDB", "#1F2937", "#5B6472"
SENTIMENTS = ["Positive", "Neutral", "Negative"]
SENT_COLORS = {"Positive": "#1B9E77", "Neutral": "#8A94A6", "Negative": "#D1495B"}

# VADER's standard decision thresholds on the compound score
POS_T, NEG_T = 0.05, -0.05

# --- rule-engine thresholds (all ratings are normalised to a 0-10 scale, whatever the source scale was) ---
SCALE_MAX = 10
BAND_EXCELLENT, BAND_VERY_GOOD, BAND_GOOD, BAND_NEEDS = 9.0, 8.0, 7.0, 6.0
STRENGTH_MIN = 8.4          # parameter average >= this -> strength
WEAK_MAX = 7.0              # parameter average <  this -> weakness
CRITICAL_MAX = 6.0          # parameter average <  this -> high-priority issue
BELOW_DEPT_GAP = 0.60       # parameter this far below the department average -> note
NEG_SHARE_HIGH = 0.30       # >=30 % negative comments -> concern
POS_SHARE_HIGH = 0.60       # >=60 % positive comments -> strength
THEME_CONCERN = -0.10       # theme average compound <= this -> concern
THEME_STRENGTH = 0.25       # theme average compound >= this -> strength
MIN_THEME_MENTIONS = 2      # a theme needs this many comments to count as evidence
MIN_RESPONSES = 5           # fewer responses -> "low sample" warning
HIGH_SPREAD_STD = 2.4       # std-dev of overall rating -> "divided opinions"

OVERALL = "__overall__"
OVERALL_LABEL = "Overall rating"

# =====================================================================================
# 2. NLP RESOURCES
# =====================================================================================
# Small education-domain additions to the VADER lexicon (hand-assigned valence, -4..+4).
# VADER does not know words such as "outdated" or "approachable"; adding them is a standard,
# transparent way of adapting a lexicon model to a domain. Shown to the user in the app.
DOMAIN_LEXICON = {
    # negative
    "outdated": -2.0, "rushed": -1.6, "rush": -1.2, "hurry": -1.0, "hurried": -1.2,
    "irregular": -1.5, "unclear": -1.8, "confusing": -1.8, "incomplete": -1.6,
    "insufficient": -1.5, "lacking": -1.4, "lacks": -1.4, "unstructured": -1.5,
    "disorganized": -1.6, "monotonous": -1.6, "delayed": -1.3, "cancelled": -1.3,
    "canceled": -1.3, "cancels": -1.3, "late": -1.0, "slow": -0.8, "fast": -0.8,
    "tough": -1.0, "heavy": -1.0, "tight": -0.8, "uncovered": -1.3, "theoretical": -0.8,
    # positive
    "approachable": 1.8, "knowledgeable": 2.0, "interactive": 1.5, "punctual": 1.5,
    "structured": 1.0, "relevant": 1.3, "updated": 1.2, "practical": 1.0, "hands-on": 1.2,
    "regular": 0.8, "organized": 1.3, "insightful": 1.8, "patient": 1.5, "doubt-solving": 1.2,
}

# Theme detection: regular-expression keyword lexicon (rule based, no training involved)
THEME_TERMS = {
    "Explanation & Clarity": [r"explain\w*", r"explanation\w*", r"clarity", r"clear\w*", r"understand\w*",
                              r"concepts?", r"easy to follow", r"confus\w*", r"unclear", r"lectures?",
                              r"teaching method", r"structured", r"unstructured"],
    "Pace of Teaching": [r"pace", r"fast", r"slow\w*", r"speed", r"rush\w*", r"hurr\w*", r"quick\w*"],
    "Practicals & Labs": [r"practicals?", r"labs?", r"hands-?on", r"demos?", r"demonstrations?",
                          r"projects?", r"tools?", r"real[- ]world", r"case stud\w*"],
    "Doubt Solving & Interaction": [r"doubts?", r"questions?", r"interact\w*", r"discuss\w*",
                                    r"approachable", r"responsive", r"engag\w*", r"participat\w*"],
    "Study Material & Notes": [r"notes?", r"materials?", r"slides?", r"ppts?", r"resources?",
                               r"references?", r"books?", r"handouts?"],
    "Punctuality & Attendance": [r"punctual\w*", r"late", r"on time", r"attendance", r"absent",
                                 r"cancel\w*", r"irregular", r"regular\w*"],
    "Assignments & Workload": [r"assignments?", r"homework", r"workload", r"deadlines?", r"burden",
                               r"submissions?"],
    "Syllabus Coverage": [r"syllabus", r"cover\w*", r"coverage", r"portions?", r"incomplete",
                          r"uncovered"],
    "Course Content & Relevance": [r"content", r"curriculum", r"relevan\w*", r"industry", r"outdated",
                                   r"updated?", r"latest", r"examples?", r"theoretical"],
    "Exams & Evaluation": [r"exams?", r"tests?", r"quiz\w*", r"grading", r"marks?", r"marking",
                           r"evaluation", r"assessments?", r"internals?"],
    "Behaviour & Support": [r"friendly", r"kind", r"helpful", r"support\w*", r"rude", r"strict",
                            r"motivat\w*", r"inspir\w*", r"patient", r"polite", r"respect\w*",
                            r"encourag\w*", r"mentor\w*", r"attitude"],
    "Subject Knowledge": [r"knowledge\w*", r"expert\w*", r"experience\w*", r"command"],
}
THEME_PATTERNS = {t: re.compile(r"\b(?:" + "|".join(terms) + r")\b", re.I)
                  for t, terms in THEME_TERMS.items()}

# Clause splitting lets a mixed comment ("great labs but too fast") score each part separately
CLAUSE_SPLIT = re.compile(r"[.!?;\n]+|\b(?:but|however|although|though|whereas)\b", re.I)

# What to suggest when a theme is a concern (rule base)
THEME_ADVICE = {
    "Explanation & Clarity": "Break complex topics into smaller steps, add worked examples and end each class with a 2-minute recap.",
    "Pace of Teaching": "Check understanding at regular points (quick poll or question) and adjust the pace; add short revision slots.",
    "Practicals & Labs": "Increase hands-on lab time and demonstrations; link each theory topic to a small practical exercise.",
    "Doubt Solving & Interaction": "Reserve the last 10 minutes of class for questions and announce doubt-clearing hours or an online forum.",
    "Study Material & Notes": "Share slides and notes before class on the college portal and add a short reading list per unit.",
    "Punctuality & Attendance": "Start and end classes on schedule and inform students early about any rescheduled or cancelled class.",
    "Assignments & Workload": "Spread assignments evenly through the term, publish deadlines in advance and balance the workload with other subjects.",
    "Syllabus Coverage": "Prepare a unit-wise teaching plan at the start of the term and track progress against it every two weeks.",
    "Course Content & Relevance": "Refresh examples with recent real-world cases and industry tools to keep the content current.",
    "Exams & Evaluation": "Share marking schemes, discuss model answers after tests and keep question papers aligned with the syllabus.",
    "Behaviour & Support": "Adopt a more approachable and encouraging tone; offer regular one-to-one mentoring slots.",
    "Subject Knowledge": "Prepare deeper reference material and invite industry experts or guest lectures to strengthen the subject depth.",
}

# What to suggest when a rated parameter is low (matched on the column name)
PARAM_ADVICE = [
    (r"knowledge|expert|command|depth", "Strengthen subject depth with updated references, case studies and guest sessions."),
    (r"clarity|explain|communicat|teach|deliver", "Improve delivery with step-by-step explanations, worked examples and visual aids."),
    (r"punctual|time|regular|attendance", "Keep to the timetable, start on time and give advance notice of any schedule change."),
    (r"interact|doubt|engag|respons|discuss", "Encourage questions, run short discussions and set aside doubt-clearing time."),
    (r"syllabus|coverage|content|curriculum", "Follow a unit-wise teaching plan so the syllabus is completed with enough revision time."),
    (r"material|notes|resource|slide|reference", "Provide better notes, slides and references before each unit starts."),
    (r"practical|lab|hands", "Add more lab sessions and hands-on exercises tied to the lecture topics."),
    (r"assign|workload|homework", "Balance the number and difficulty of assignments and publish deadlines early."),
    (r"evaluat|exam|assess|fair|marking", "Make evaluation transparent: share rubrics and review answers after tests."),
    (r"behav|attitude|approach|support|motivat|friendly", "Be more approachable and encouraging; hold open mentoring hours."),
]

STOPWORDS = set("""a an the and or but if of to in on at by for with from as is are was were be been being am do does did
have has had i me my we our you your he she it its they them their this that these those there here so very too really
quite just also not no nor can could will would should may might must than then when what which who whom while about
into over under again further once only own same such both each few other some any all more most up down out off
because until against between during before after above below s t don didn doesn isn wasn aren ve ll re d""".split())
# Very generic words that carry no topic information
GENERIC = set("""sir madam mam maam teacher faculty professor prof dr class classes subject course student students
teaching teach teaches lecture lectures good great nice best excellent bad better well much many more lot things thing
sometimes always one get got make makes want need needs like please thanks thank""".split())

RATING_LABELS = {"outstanding": 5, "excellent": 5, "very good": 4, "good": 4, "satisfactory": 3,
                 "average": 3, "fair": 2, "poor": 2, "very poor": 1, "bad": 1}
COMMENT_NOISE = {"", "nan", "none", "na", "n/a", "nil", "-", "--", ".", "no", "no comments", "no comment",
                 "no suggestion", "no suggestions", "nothing", "null", "not applicable"}

FACULTY_HINTS = ["faculty", "teacher", "instructor", "professor", "lecturer", "staff", "trainer", "tutor", "mentor"]
COMMENT_HINTS = ["comment", "remark", "feedback", "suggest", "review", "opinion", "description", "written", "additional"]
SUBJECT_HINTS = ["subject", "course", "paper", "module"]
RESPONDENT_HINTS = ["filled by", "respondent", "no of responses", "responses", "participants", "no of students",
                    "students filled", "feedback count"]
RATING_HINTS = ["rating", "rate", "score", "knowledge", "clarity", "punctual", "interaction", "coverage",
                "material", "overall", "communication", "teaching", "explain", "preparation", "helpful",
                "behaviour", "behavior", "delivery", "evaluation", "engagement", "support"]
ID_RE = re.compile(r"(?:^|[\s_./\-])(?:id|roll|reg|regd|sr|sno|serial|sem|semester|year|age|section|sec|batch|grade|"
                   r"division|phone|mobile|code|date|enrol\w*|no|number|sl)(?:$|[\s_./\-])")
TITLE_RE = re.compile(r"^(?:dr|prof|professor|mr|mrs|ms|mx|sir|madam|er)\b\.?\s", re.I)
HEADER_WORDS = set(FACULTY_HINTS + COMMENT_HINTS + SUBJECT_HINTS + RATING_HINTS +
                   ["student", "name", "id", "roll", "sem", "semester", "sr", "no"])


# =====================================================================================
# 3. FILE EXTRACTION  (Excel / CSV / PDF  ->  one tidy DataFrame)
# =====================================================================================
def _norm(x) -> str:
    return re.sub(r"\s+", " ", str(x)).strip().lower()


def _is_blank(v) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and np.isnan(v):
        return True
    return str(v).strip().lower() in {"", "nan", "none", "nat", "null"}


def _read_csv(data: bytes) -> pd.DataFrame:
    text = data.decode("utf-8-sig", errors="replace")
    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    rows = list(csv.reader(io.StringIO(text), dialect))
    width = max((len(r) for r in rows), default=0)
    return pd.DataFrame([r + [None] * (width - len(r)) for r in rows], dtype=object)


def _read_pdf(data: bytes, name: str) -> tuple[list[tuple[str, pd.DataFrame]], list[str]]:
    """Extract tables from a text-based PDF with pdfplumber (scanned/image PDFs need OCR - unsupported)."""
    try:
        import pdfplumber
    except ImportError as e:  # pragma: no cover
        raise ValueError("PDF support needs the 'pdfplumber' package:  pip install pdfplumber") from e

    def collect(settings):
        found: dict[int, list[list[str]]] = {}
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for page in pdf.pages:
                tables = page.extract_tables(settings) if settings else page.extract_tables()
                for tbl in tables:
                    rows = [[(c or "").replace("\n", " ").strip() for c in r]
                            for r in tbl if r and any((c or "").strip() for c in r)]
                    if rows and len(rows[0]) >= 2:
                        found.setdefault(len(rows[0]), []).extend(rows)
        return found

    notes: list[str] = []
    found = collect(None)
    if not found:
        found = collect({"vertical_strategy": "text", "horizontal_strategy": "text"})
        if found:
            notes.append(f"{name}: no ruled tables found, columns were inferred from text alignment - please check the detected columns.")
    if not found:
        lines: list[str] = []
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for page in pdf.pages:
                lines += (page.extract_text() or "").splitlines()
        rows = [re.split(r"\s{2,}|\t|\|", ln.strip()) for ln in lines if ln.strip()]
        rows = [r for r in rows if len(r) >= 3]
        if len(rows) >= 3:
            found = {max(len(r) for r in rows): [r + [""] * (max(len(x) for x in rows) - len(r)) for r in rows]}
            notes.append(f"{name}: text-only extraction was used - please check the detected columns.")
    if not found:
        raise ValueError(f"No table or readable text found in '{name}'. If this is a scanned/image PDF, "
                         "export the report as Excel from the portal instead (OCR is not supported).")
    tables = [(f"{name} ({k} columns)", pd.DataFrame(rows, dtype=object)) for k, rows in found.items()]
    return tables, notes


def read_raw_tables(name: str, data: bytes) -> tuple[list[tuple[str, pd.DataFrame]], list[str]]:
    ext = name.lower().rsplit(".", 1)[-1]
    if ext in ("xlsx", "xlsm", "xls"):
        try:
            sheets = pd.read_excel(io.BytesIO(data), sheet_name=None, header=None, dtype=object)
        except Exception as e:
            raise ValueError(f"Could not read Excel file '{name}': {e}") from e
        return [(f"{name} / {sh}", raw) for sh, raw in sheets.items()], []
    if ext in ("csv", "tsv", "txt"):
        return [(name, _read_csv(data))], []
    if ext == "pdf":
        return _read_pdf(data, name)
    raise ValueError(f"Unsupported file type '.{ext}'. Please upload .xlsx, .xls, .csv or .pdf.")


def find_header_row(raw: pd.DataFrame, scan: int = 25) -> int:
    """Portal exports often have title rows above the real header - score each early row."""
    best_i, best = 0, -1e9
    for i in range(min(scan, len(raw))):
        vals = [str(v).strip() for v in raw.iloc[i].tolist() if not _is_blank(v)]
        if len(vals) < 2:
            continue
        text = [v for v in vals if not re.fullmatch(r"-?\d+(?:\.\d+)?", v)]
        hits = sum(any(w in v.lower() for w in HEADER_WORDS) for v in text)
        score = hits * 3 + len(text) - 2 * (len(vals) - len(text))
        if score > best:
            best_i, best = i, score
    return best_i


def tidy_table(raw: pd.DataFrame) -> pd.DataFrame | None:
    if raw is None or raw.empty:
        return None
    raw = raw.astype(object).map(lambda v: np.nan if _is_blank(v) else (v.strip() if isinstance(v, str) else v))
    raw = raw.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
    if len(raw) < 2 or raw.shape[1] < 2:
        return None
    h = find_header_row(raw)
    header = []
    for j, v in enumerate(raw.iloc[h].tolist()):
        header.append(f"Column {j + 1}" if _is_blank(v) else re.sub(r"\s+", " ", str(v)).strip())
    seen: Counter = Counter()
    unique = []
    for c in header:                       # make duplicate headers unique
        seen[c] += 1
        unique.append(c if seen[c] == 1 else f"{c} ({seen[c]})")
    df = raw.iloc[h + 1:].copy()
    df.columns = unique
    if len(df):                            # drop header rows repeated on every PDF page
        hn = [_norm(x) for x in header]
        is_hdr = df.apply(lambda r: sum(_norm(v) == k for v, k in zip(r.tolist(), hn)) >= max(2, 0.6 * len(hn)),
                          axis=1)
        df = df[~is_hdr]
    df = df.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
    return df if len(df) else None


def combine_tables(named: list[tuple[str, pd.DataFrame]]) -> tuple[pd.DataFrame, list[str]]:
    """Merge tables that share the same columns (e.g. several sheets / PDF pages / files)."""
    if not named:
        raise ValueError("No feedback table could be found in the uploaded file(s).")
    named = sorted(named, key=lambda t: len(t[1]), reverse=True)
    ref_name, ref = named[0]
    ref_key = {_norm(c) for c in ref.columns}
    parts, notes = [ref], []
    for label, df in named[1:]:
        if {_norm(c) for c in df.columns} == ref_key:
            df = df.rename(columns={c: next(r for r in ref.columns if _norm(r) == _norm(c)) for c in df.columns})
            parts.append(df)
        else:
            notes.append(f"Skipped '{label}' - its columns differ from the main table '{ref_name}'.")
    return pd.concat(parts, ignore_index=True), notes


# =====================================================================================
# 4. COLUMN DETECTION  (faculty / comments / ratings)
# =====================================================================================
@dataclass
class Detected:
    faculty: str | None
    comment: str | None
    subject: str | None
    ratings: list[str]
    overall: str | None
    respondents: str | None = None     # summary reports: number of students behind each row's averages


def _numeric_part(s: pd.Series) -> pd.Series:
    txt = s.astype(str)
    return pd.to_numeric(txt.str.replace(",", ".", regex=False)
                         .str.extract(r"^\s*(-?\d+(?:\.\d+)?)\s*(?:/\s*\d+)?\s*$")[0], errors="coerce")


def is_label_rating(s: pd.Series) -> bool:
    """True when a column holds words ('Excellent', 'Poor') instead of numbers."""
    return _numeric_part(s).notna().sum() < 0.6 * max(int(s.notna().sum()), 1)


def rating_series(s: pd.Series) -> pd.Series:
    """Numeric ratings ('4', '4.5', '4/5') or text labels ('Excellent', 'Good', ...)."""
    txt = s.astype(str)
    num = _numeric_part(s)
    need = 0.6 * max(int(s.notna().sum()), 1)
    if num.notna().sum() >= need:
        return num
    mapped = txt.str.strip().str.lower().map(RATING_LABELS)
    if mapped.notna().sum() >= need:
        return mapped.astype(float)
    return num


def _profile(s: pd.Series) -> dict:
    v = s.dropna().astype(str).str.strip()
    v = v[v != ""]
    n = len(v)
    if n == 0:
        return dict(n=0, num=0.0, avg_len=0.0, uniq=1.0, title=0.0)
    return dict(n=n, num=float(pd.to_numeric(v, errors="coerce").notna().mean()),
                avg_len=float(v.str.len().mean()), uniq=v.nunique() / n,
                title=float(v.str.match(TITLE_RE).mean()))


def detect_columns(df: pd.DataFrame) -> Detected:
    cols = list(df.columns)
    low = {c: _norm(c) for c in cols}
    prof = {c: _profile(df[c]) for c in cols}
    hint = lambda c, words: any(w in low[c] for w in words)          # noqa: E731
    text_cols = [c for c in cols if prof[c]["n"] > 0 and prof[c]["num"] < 0.3]

    comment, best = None, 0.0                                         # written comments
    for c in text_cols:
        h = hint(c, COMMENT_HINTS)
        if not (h or prof[c]["avg_len"] >= 25):
            continue
        if not h and hint(c, SUBJECT_HINTS + ["department", "dept", "designation", "programme", "program"]):
            continue                                   # descriptive columns are not comments
        if not h and prof[c]["n"] >= 5 and prof[c]["uniq"] < 0.2:
            continue                                   # long text that repeats on every row is a label, not a comment
        score = (6 if h else 0) + min(prof[c]["avg_len"], 120) / 12
        if score > best:
            comment, best = c, score

    faculty, best = None, 2.0                                         # faculty names
    for c in text_cols:
        if c == comment or ID_RE.search(low[c]) or "student" in low[c]:
            continue
        if hint(c, SUBJECT_HINTS) and not hint(c, FACULTY_HINTS):
            continue
        score = ((6 if hint(c, FACULTY_HINTS) else 0) + 6 * prof[c]["title"]
                 + (1.5 * (1 - prof[c]["uniq"]) if prof[c]["avg_len"] < 45 else -5))
        if score > best:
            faculty, best = c, score

    subject = next((c for c in text_cols if c not in (comment, faculty) and hint(c, SUBJECT_HINTS)
                    and not ID_RE.search(low[c])), None)

    respondents = None                                                # "Filled By" / "Respondents" counts
    for c in cols:
        if c in (faculty, comment, subject) or not hint(c, RESPONDENT_HINTS):
            continue
        v = pd.to_numeric(df[c], errors="coerce")
        if v.notna().mean() >= 0.9 and (v.dropna() >= 0).all() and (v.dropna() % 1 == 0).all():
            respondents = c
            break

    ratings = []                                                      # rating columns
    for c in cols:
        if c in (faculty, comment, subject, respondents) or ID_RE.search(low[c]):
            continue
        nn = int(df[c].notna().sum())
        if nn == 0:
            continue
        s = rating_series(df[c])
        if s.notna().sum() / nn < 0.7:
            continue
        v = s.dropna()
        if v.min() < 0 or v.max() > 10:
            continue
        if v.nunique() > 12 and not hint(c, RATING_HINTS):
            continue
        ratings.append(c)
    overall = next((c for c in ratings if "overall" in low[c]), None)
    return Detected(faculty, comment, subject, ratings, overall, respondents)


# =====================================================================================
# 5. DATA PREPARATION
# =====================================================================================
def clean_name(v) -> str | float:
    if _is_blank(v):
        return np.nan
    return re.sub(r"\s+", " ", str(v)).strip(" ,;:")


def clean_comment(v) -> str:
    if _is_blank(v):
        return ""
    t = re.sub(r"\s+", " ", str(v)).strip()
    return "" if t.lower() in COMMENT_NOISE else t


def prepare_data(df: pd.DataFrame, faculty_col, comment_col, subject_col, rating_cols, overall_col,
                 scale_mode: str = "Auto", resp_col=None) -> tuple[pd.DataFrame, list[str], dict]:
    out = pd.DataFrame(index=df.index)
    info = {"filled_faculty": 0, "scale": 5, "aggregated": resp_col is not None}
    # Summary reports: every row is already an average over N students -> weight rows by N
    out["Weight"] = pd.to_numeric(df[resp_col], errors="coerce").fillna(0).clip(lower=0) if resp_col else 1.0

    if faculty_col:
        f = df[faculty_col].map(clean_name)
        info["filled_faculty"] = int(f.isna().sum() - f.ffill().isna().sum())   # merged-cell style exports
        f = f.ffill().fillna("Unknown faculty").astype(str)
        key = f.str.lower().str.replace(r"[^\w]+", " ", regex=True).str.strip()
        display = f.groupby(key).agg(lambda s: s.mode().iat[0])                  # most common spelling
        out["Faculty"] = key.map(display)
    else:
        out["Faculty"] = "All respondents"
    out["Subject"] = df[subject_col].map(lambda v: "" if _is_blank(v) else str(v).strip()) if subject_col else ""
    out["Comment"] = df[comment_col].map(clean_comment) if comment_col else ""

    raw = {c: rating_series(df[c]) for c in rating_cols}
    labelled = {c for c in rating_cols if is_label_rating(df[c])}          # word labels are always on a 1-5 scale
    if scale_mode == "Auto":
        mx = max((s.max() for c, s in raw.items() if c not in labelled and s.notna().any()), default=5)
        scale = 5 if mx <= 5 else 10
    else:
        scale = int(scale_mode)
    info["scale"] = scale
    for c, s in raw.items():
        out[c] = (s * SCALE_MAX / (5 if c in labelled else scale)).clip(0, SCALE_MAX)

    params = [c for c in rating_cols if c != overall_col] or list(rating_cols)
    row_mean = out[params].mean(axis=1)
    out[OVERALL] = out[overall_col].fillna(row_mean) if overall_col else row_mean
    return out.reset_index(drop=True), params, info


# =====================================================================================
# 6. AI / NLP LAYER  (VADER + theme detection + keyword extraction)
# =====================================================================================
@st.cache_resource
def get_analyzer() -> SentimentIntensityAnalyzer:
    sia = SentimentIntensityAnalyzer()
    sia.lexicon.update(DOMAIN_LEXICON)          # domain adaptation of the VADER lexicon
    return sia


def classify(compound: float) -> str:
    return "Positive" if compound >= POS_T else "Negative" if compound <= NEG_T else "Neutral"


def split_clauses(text: str) -> list[str]:
    return [p.strip() for p in CLAUSE_SPLIT.split(text) if p and len(p.strip()) >= 3]


def detect_themes(text: str) -> list[str]:
    return [t for t, pat in THEME_PATTERNS.items() if pat.search(text)]


@st.cache_data(show_spinner="Running VADER sentiment analysis and theme detection...")
def score_comments(texts: tuple[str, ...]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Comment-level VADER scores + clause-level (theme, compound) hits."""
    sia = get_analyzer()
    rows, hits = [], []
    for pos, t in enumerate(texts):
        if not t:
            rows.append((np.nan, np.nan, np.nan, np.nan, np.nan, []))
            continue
        s = sia.polarity_scores(t)
        themes: list[str] = []
        for clause in split_clauses(t):
            found = detect_themes(clause)
            if found:
                cc = sia.polarity_scores(clause)["compound"]
                hits += [(pos, th, cc, clause) for th in found]
                themes += found
        rows.append((s["compound"], s["pos"], s["neu"], s["neg"], classify(s["compound"]), sorted(set(themes))))
    return (pd.DataFrame(rows, columns=["Compound", "Pos", "Neu", "Neg", "Sentiment", "Themes"]),
            pd.DataFrame(hits, columns=["pos", "Theme", "ClauseCompound", "Clause"]))


def _tokens(text: str) -> list[tuple[str, bool]]:
    """Words of a text as (stem, is_filler). Short words are kept (flagged) so that two words
    separated by a stop-word such as 'to' are never treated as neighbours."""
    out = []
    for raw in re.findall(r"[a-z][a-z'\-]*", text.lower()):
        raw = raw.strip("'-")
        stem = raw[:-1] if len(raw) > 3 and raw.endswith("s") and not raw.endswith(("ss", "is", "us")) else raw
        filler = (len(raw) < 3 or raw in STOPWORDS or stem in STOPWORDS or raw in GENERIC or stem in GENERIC)
        out.append((stem, filler))
    return out


def top_terms(texts: list[str], n: int = 12) -> list[tuple[str, int]]:
    """Keyword extraction: in how many comments does each non-filler word appear (document frequency)."""
    df_count: Counter = Counter()
    for t in texts:
        df_count.update({w for w, filler in _tokens(t) if not filler})
    return sorted(df_count.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def top_phrases(texts: list[str], n: int = 8, min_count: int = 2) -> list[tuple[str, int]]:
    """Common two-word phrases (bigrams) of neighbouring non-filler words inside one clause."""
    cnt: Counter = Counter()
    for t in texts:
        seen = set()
        for clause in split_clauses(t):
            toks = _tokens(clause)
            for (a, fa), (b, fb) in zip(toks, toks[1:]):
                if not fa and not fb:
                    seen.add(f"{a} {b}")
        cnt.update(seen)
    return sorted([kv for kv in cnt.items() if kv[1] >= min_count], key=lambda kv: (-kv[1], kv[0]))[:n]


# =====================================================================================
# 7. PROFILES (statistics per faculty) + RULE-BASED RECOMMENDATION ENGINE
# =====================================================================================
@dataclass
class Profile:
    name: str
    n: int
    n_comments: int
    overall_mean: float
    overall_median: float
    overall_std: float
    aggregated: bool
    params: pd.DataFrame
    sent_counts: dict
    sent_pct: dict
    mean_compound: float
    themes: pd.DataFrame
    keywords: list
    phrases: list
    pos_keywords: list
    neg_keywords: list
    top_pos: list
    top_neg: list
    subjects: list
    data: pd.DataFrame


def rating_band(x: float) -> tuple[str, str]:
    if x >= BAND_EXCELLENT:
        return "Excellent", "#12805C"
    if x >= BAND_VERY_GOOD:
        return "Very Good", "#2F8F3E"
    if x >= BAND_GOOD:
        return "Good", "#A86400"
    if x >= BAND_NEEDS:
        return "Needs Improvement", "#C2410C"
    return "Critical", "#B91C1C"


def theme_table(hits: pd.DataFrame) -> pd.DataFrame:
    cols = ["Theme", "Mentions", "Avg Compound", "Positive", "Negative", "Status"]
    if hits.empty:
        return pd.DataFrame(columns=cols)
    g = hits.groupby("Theme").agg(Mentions=("pos", "nunique"), **{"Avg Compound": ("ClauseCompound", "mean")},
                                  Positive=("ClauseCompound", lambda x: int((x >= POS_T).sum())),
                                  Negative=("ClauseCompound", lambda x: int((x <= NEG_T).sum()))).reset_index()
    g["Status"] = np.where(g["Avg Compound"] <= THEME_CONCERN, "Concern",
                           np.where(g["Avg Compound"] >= THEME_STRENGTH, "Strength", "Mixed / neutral"))
    return g.sort_values(["Mentions", "Theme"], ascending=[False, True]).reset_index(drop=True)[cols]


def wmean(values: pd.Series, weights: pd.Series) -> float:
    m = values.notna() & (weights > 0)
    return float(np.average(values[m], weights=weights[m])) if m.any() else float("nan")


def build_profile(name: str, d: pd.DataFrame, hits: pd.DataFrame, params: list[str],
                  aggregated: bool = False) -> Profile:
    ov = d[OVERALL].dropna()
    w = d["Weight"]
    scored = d[d["Sentiment"].notna()]
    n_c = len(scored)
    counts = {k: int((scored["Sentiment"] == k).sum()) for k in SENTIMENTS}
    pct = {k: (100.0 * counts[k] / n_c if n_c else 0.0) for k in SENTIMENTS}
    stats = d[params].agg(["count", "mean", "median", "std", "min", "max"]).T
    stats.columns = ["Count", "Mean", "Median", "Std Dev", "Min", "Max"]
    stats["Count"] = [float(w[d[c].notna()].sum()) for c in params]          # students behind each parameter
    stats["Mean"] = [wmean(d[c], w) for c in params]                         # weighted by respondents
    if aggregated:                                                           # median / std of group averages are meaningless
        stats["Median"] = np.nan
        stats["Std Dev"] = np.nan
    texts = scored["Comment"].tolist()
    pos_texts = scored.loc[scored["Sentiment"] == "Positive", "Comment"].tolist()
    neg_texts = scored.loc[scored["Sentiment"] == "Negative", "Comment"].tolist()
    ranked = scored.sort_values("Compound", ascending=False)
    top_pos = [(r.Comment, r.Compound) for r in ranked.head(3).itertuples() if r.Compound >= POS_T]
    top_neg = [(r.Comment, r.Compound) for r in ranked.tail(3).iloc[::-1].itertuples() if r.Compound <= NEG_T]
    return Profile(
        name=name, n=int(round(w.sum())), n_comments=n_c, aggregated=aggregated,
        overall_mean=wmean(d[OVERALL], w),
        overall_median=float("nan") if aggregated or not len(ov) else float(ov.median()),
        overall_std=0.0 if aggregated or len(ov) < 2 else float(ov.std()),
        params=stats, sent_counts=counts, sent_pct=pct,
        mean_compound=float(scored["Compound"].mean()) if n_c else float("nan"),
        themes=theme_table(hits), keywords=top_terms(texts), phrases=top_phrases(texts),
        pos_keywords=top_terms(pos_texts, 8), neg_keywords=top_terms(neg_texts, 8),
        top_pos=top_pos, top_neg=top_neg,
        subjects=sorted({s for s in d["Subject"] if s}), data=d)


def param_advice(param: str) -> str:
    for pat, text in PARAM_ADVICE:
        if re.search(pat, param.lower()):
            return text
    return "Review this area with students and set one or two concrete actions for next term."


def generate_insights(p: Profile, dept: Profile | None = None, rank: int | None = None,
                      n_fac: int = 1) -> dict:
    """Transparent IF-THEN rules over ratings, sentiment and themes. Returns findings / strengths /
    weaknesses / suggestions, each suggestion carrying the rule that fired."""
    findings, strengths, weaknesses, sugg = [], [], [], []
    band, _ = rating_band(p.overall_mean)
    if p.aggregated:
        findings.append(f"Average overall rating is {p.overall_mean:.2f}/{SCALE_MAX} ({band}), based on {p.n} student responses "
                        "(summary report: averages per question, not individual answers).")
    else:
        findings.append(f"Average overall rating is {p.overall_mean:.2f}/{SCALE_MAX} ({band}) from {p.n} responses "
                        f"(median {p.overall_median:.1f}).")
    if dept is not None and rank is not None and n_fac > 1:
        diff = p.overall_mean - dept.overall_mean
        findings.append(f"This is {abs(diff):.2f} points {'above' if diff >= 0 else 'below'} the department average "
                        f"({dept.overall_mean:.2f}); ranked #{rank} of {n_fac} faculty.")
    if p.n < MIN_RESPONSES:
        findings.append(f"Only {p.n} responses - treat these results with caution (minimum recommended: {MIN_RESPONSES}).")
    if p.n_comments:
        findings.append(f"VADER classified {p.sent_pct['Positive']:.0f}% of {p.n_comments} comments as positive, "
                        f"{p.sent_pct['Neutral']:.0f}% neutral and {p.sent_pct['Negative']:.0f}% negative "
                        f"(mean compound {p.mean_compound:+.2f}).")
        if p.n_comments < MIN_RESPONSES:
            findings.append("Very few written comments - sentiment results are indicative only.")
    else:
        findings.append("No written comments were found, so sentiment and theme analysis were skipped.")

    ps = p.params["Mean"].dropna().sort_values()
    if len(ps) > 1:
        findings.append(f"Highest rated: {ps.index[-1]} ({ps.iloc[-1]:.2f}). Lowest rated: {ps.index[0]} ({ps.iloc[0]:.2f}).")
    if p.overall_std >= HIGH_SPREAD_STD:
        findings.append(f"Opinions are divided (std-dev {p.overall_std:.2f}) - students rate this teacher very differently.")
    strong_t = p.themes[(p.themes["Mentions"] >= 1)].head(3)
    if len(strong_t):
        findings.append("Most discussed themes: " + ", ".join(f"{r.Theme} ({r.Mentions})" for r in strong_t.itertuples()) + ".")

    # ---- rating rules
    for param, val in ps.items():
        gap = None if dept is None or param not in dept.params.index else val - dept.params.loc[param, "Mean"]
        if val < CRITICAL_MAX:
            weaknesses.append(f"{param}: {val:.2f}/{SCALE_MAX} (very low)")
            sugg.append(("High", param_advice(param), f"Rule R1: '{param}' average {val:.2f} < {CRITICAL_MAX}"))
        elif val < WEAK_MAX:
            weaknesses.append(f"{param}: {val:.2f}/{SCALE_MAX} (below target)")
            sugg.append(("Medium", param_advice(param), f"Rule R2: '{param}' average {val:.2f} < {WEAK_MAX}"))
        elif gap is not None and n_fac > 1 and gap <= -BELOW_DEPT_GAP:
            sugg.append(("Low", param_advice(param),
                         f"Rule R3: '{param}' is {abs(gap):.2f} below the department average"))
    for param, val in ps.sort_values(ascending=False).items():
        if val >= STRENGTH_MIN and len([s for s in strengths if f"/{SCALE_MAX}" in s]) < 3:
            strengths.append(f"{param}: {val:.2f}/{SCALE_MAX}")

    # ---- sentiment + theme rules
    if p.n_comments:
        neg_share, pos_share = p.sent_pct["Negative"] / 100, p.sent_pct["Positive"] / 100
        if pos_share >= POS_SHARE_HIGH:
            strengths.append(f"{p.sent_pct['Positive']:.0f}% of written comments are positive")
        if neg_share >= NEG_SHARE_HIGH:
            weaknesses.append(f"{p.sent_pct['Negative']:.0f}% of written comments are negative")
            sugg.append(("High", "Read the negative comments in the Comments tab and discuss recurring points with students.",
                         f"Rule R4: negative comments {p.sent_pct['Negative']:.0f}% >= {NEG_SHARE_HIGH:.0%}"))
        if p.overall_mean >= BAND_VERY_GOOD and neg_share >= NEG_SHARE_HIGH:
            sugg.append(("Medium", "Ratings are high but many comments are negative - the numbers may hide specific complaints.",
                         "Rule R5: rating high AND negative comment share high"))
        if p.overall_mean < BAND_GOOD and pos_share >= POS_SHARE_HIGH:
            sugg.append(("Low", "Ratings are low although comments are positive - check the rating scale / detected columns.",
                         "Rule R6: rating low AND positive comment share high"))
    for r in p.themes.itertuples():
        if r.Mentions < MIN_THEME_MENTIONS:
            continue
        if r.Status == "Concern":
            weaknesses.append(f"Theme '{r.Theme}' is mostly negative ({r.Mentions} comments, avg {r._3:+.2f})")
            prio = "High" if (r.Mentions >= 3 and r._3 <= -0.30) else "Medium"
            sugg.append((prio, THEME_ADVICE.get(r.Theme, "Address this recurring topic with students."),
                         f"Rule R7: negative theme '{r.Theme}' ({r.Mentions} mentions, avg compound {r._3:+.2f})"))
        elif r.Status == "Strength":
            strengths.append(f"Theme '{r.Theme}' is praised ({r.Mentions} comments, avg {r._3:+.2f})")
    if p.overall_std >= HIGH_SPREAD_STD:
        sugg.append(("Low", "Collect section-wise or batch-wise feedback to understand why opinions are divided.",
                     f"Rule R8: rating std-dev {p.overall_std:.2f} >= {HIGH_SPREAD_STD}"))
    if not sugg:
        sugg.append(("Low", "No issues detected - maintain current practices and share good practices with colleagues.",
                     "Rule R9: no weakness rule fired"))
    if not strengths:
        strengths.append("No parameter or theme stood out as a clear strength in this data")
    if not weaknesses:
        weaknesses.append("No clear weakness detected by the rules")
    order = {"High": 0, "Medium": 1, "Low": 2}
    seen, uniq = set(), []
    for item in sorted(sugg, key=lambda s: order[s[0]]):
        if item[1] not in seen:
            seen.add(item[1])
            uniq.append(item)
    return dict(findings=findings, strengths=strengths, weaknesses=weaknesses, suggestions=uniq)


def build_all_profiles(clean: pd.DataFrame, hits: pd.DataFrame, params: list[str], aggregated: bool = False):
    hits = hits.merge(clean[["Faculty"]], left_on="pos", right_index=True, how="left") if len(hits) else hits.assign(Faculty=[])
    dept = build_profile("All Faculty", clean, hits, params, aggregated)
    profiles = {n: build_profile(n, g, hits[hits["Faculty"] == n], params, aggregated)
                for n, g in clean.groupby("Faculty", sort=True)}
    return dept, profiles


# =====================================================================================
# 8. PLOTLY CHARTS
# =====================================================================================
def _style(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    fig.update_layout(template="plotly_white", height=height, title=dict(text=title, x=0, font=dict(size=16, color=INK)),
                      margin=dict(l=10, r=20, t=55, b=15), paper_bgcolor="white", plot_bgcolor="white",
                      font=dict(family="Inter, Segoe UI, Arial, sans-serif", size=13, color=INK),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    return fig


def fig_ranking(profiles: dict, dept_mean: float) -> go.Figure:
    ps = sorted(profiles.values(), key=lambda p: p.overall_mean)
    fig = go.Figure(go.Bar(x=[p.overall_mean for p in ps], y=[p.name for p in ps], orientation="h",
                           marker_color=[rating_band(p.overall_mean)[1] for p in ps],
                           text=[f"{p.overall_mean:.2f}" for p in ps], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}<br>Average: %{x:.2f}<extra></extra>"))
    fig.add_vline(x=dept_mean, line_dash="dash", line_color=MUTED,
                  annotation_text=f"Dept avg {dept_mean:.2f}", annotation_position="top")
    fig.update_xaxes(range=[0, SCALE_MAX * 1.08], dtick=2, title=f"Average overall rating (out of {SCALE_MAX})")
    fig.update_yaxes(automargin=True)
    return _style(fig, "Average overall rating by faculty", 120 + 52 * len(ps))


def fig_sentiment_stack(profiles: dict) -> go.Figure:
    ps = sorted(profiles.values(), key=lambda p: p.sent_pct["Positive"])
    fig = go.Figure()
    for lab in SENTIMENTS:
        fig.add_bar(name=lab, y=[p.name for p in ps], x=[p.sent_pct[lab] for p in ps], orientation="h",
                    marker_color=SENT_COLORS[lab], texttemplate="%{x:.0f}%", textfont_color="white",
                    hovertemplate="%{y}<br>" + lab + ": %{x:.1f}%<extra></extra>")
    fig.update_layout(barmode="stack")
    fig.update_xaxes(range=[0, 100], title="% of comments")
    fig.update_yaxes(automargin=True)
    return _style(fig, "Comment sentiment by faculty (VADER)", 120 + 52 * len(ps))


def fig_heatmap(profiles: dict, params: list[str]) -> go.Figure:
    names = list(profiles)
    z = [[profiles[n].params["Mean"].get(c, np.nan) for c in params] for n in names]
    fig = go.Figure(go.Heatmap(z=z, x=params, y=names, zmin=2, zmax=SCALE_MAX, hoverongaps=False,
                               colorscale=[[0, "#F4A6A6"], [0.5, "#FFF1B8"], [1, "#8FD3B0"]],
                               text=[[f"{v:.2f}" if pd.notna(v) else "" for v in row] for row in z],
                               texttemplate="%{text}", textfont=dict(color=INK, size=13),
                               colorbar=dict(title="Avg")))
    fig.update_yaxes(automargin=True, autorange="reversed")
    return _style(fig, "Average rating by faculty and parameter", 120 + 50 * len(names))


def fig_rating_vs_sentiment(profiles: dict) -> go.Figure:
    ps = [p for p in profiles.values() if p.n_comments]
    fig = go.Figure(go.Scatter(x=[p.overall_mean for p in ps], y=[p.mean_compound for p in ps], mode="markers+text",
                               text=[p.name for p in ps], textposition="top center",
                               marker=dict(size=[10 + min(p.n, 60) / 3 for p in ps], color=PRIMARY, opacity=0.8,
                                           line=dict(color="white", width=1)),
                               hovertemplate="%{text}<br>Rating %{x:.2f}<br>Mean compound %{y:+.2f}<extra></extra>"))
    fig.add_hline(y=0, line_dash="dot", line_color=MUTED)
    fig.update_xaxes(title=f"Average overall rating (1-{SCALE_MAX})")
    fig.update_yaxes(title="Mean VADER compound (-1 to +1)")
    return _style(fig, "Numeric rating vs. comment sentiment", 420)


def fig_theme_matrix(profiles: dict) -> go.Figure | None:
    frames = [p.themes.assign(Faculty=p.name) for p in profiles.values() if len(p.themes)]
    if not frames:
        return None
    allt = pd.concat(frames)
    order = allt.groupby("Theme")["Mentions"].sum().sort_values(ascending=False).index.tolist()
    names = list(profiles)
    z = [[(lambda s: s.iloc[0] if len(s) else np.nan)(allt[(allt.Faculty == n) & (allt.Theme == t)]["Avg Compound"])
          for n in names] for t in order]
    fig = go.Figure(go.Heatmap(z=z, x=names, y=order, zmin=-0.8, zmax=0.8, hoverongaps=False,
                               colorscale=[[0, "#F2A0A8"], [0.5, "#F7F7F7"], [1, "#8FD3B0"]],
                               text=[[f"{v:+.2f}" if pd.notna(v) else "" for v in row] for row in z],
                               texttemplate="%{text}", textfont=dict(color=INK, size=12),
                               colorbar=dict(title="Avg<br>compound")))
    fig.update_yaxes(automargin=True, autorange="reversed")
    return _style(fig, "Theme sentiment by faculty (green = praised, red = criticised)", 150 + 38 * len(order))


def fig_params(p: Profile, dept: Profile | None) -> go.Figure:
    s = p.params["Mean"].dropna().sort_values()
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h", name=p.name,
                           marker_color=["#12805C" if v >= STRENGTH_MIN else "#A86400" if v >= WEAK_MAX else "#B91C1C"
                                         for v in s.values],
                           text=[f"{v:.2f}" for v in s.values], textposition="outside", cliponaxis=False))
    if dept is not None:
        d = [dept.params["Mean"].get(k, np.nan) for k in s.index]
        fig.add_trace(go.Scatter(x=d, y=s.index, mode="markers", name="Department average",
                                 marker=dict(symbol="diamond", size=11, color=INK, line=dict(color="white", width=1))))
    fig.update_xaxes(range=[0, SCALE_MAX * 1.08], dtick=2, title=f"Average rating (out of {SCALE_MAX})")
    fig.update_yaxes(automargin=True)
    return _style(fig, "Average rating per parameter", 140 + 48 * len(s))


def fig_radar(p: Profile, dept: Profile | None) -> go.Figure | None:
    s = p.params["Mean"].dropna()
    if len(s) < 3:
        return None
    names, vals = list(s.index), list(s.values)
    fig = go.Figure(go.Scatterpolar(r=vals + vals[:1], theta=names + names[:1], fill="toself", name=p.name,
                                    line=dict(color=PRIMARY), fillcolor="rgba(59,91,219,0.25)"))
    if dept is not None:
        dv = [dept.params["Mean"].get(k, np.nan) for k in names]
        fig.add_trace(go.Scatterpolar(r=dv + dv[:1], theta=names + names[:1], name="Department average",
                                      line=dict(color=MUTED, dash="dash")))
    fig.update_layout(polar=dict(radialaxis=dict(range=[0, SCALE_MAX], dtick=2)))
    return _style(fig, "Rating profile vs. department", 420)


def fig_rating_dist(p: Profile) -> go.Figure:
    v = p.data[OVERALL].dropna().round().clip(1, SCALE_MAX).astype(int)
    pts = list(range(1, SCALE_MAX + 1))
    counts = [int((v == k).sum()) for k in pts]
    fig = go.Figure(go.Bar(x=[str(k) for k in pts], y=counts,
                           marker_color=["#B91C1C"] * 4 + ["#C2410C"] + ["#A86400"] + ["#2F8F3E"] * 2 + ["#12805C"] * 2,
                           text=counts, textposition="outside", cliponaxis=False))
    fig.update_xaxes(title=f"Overall rating (1-{SCALE_MAX})", type="category")
    fig.update_yaxes(title="Responses", rangemode="tozero")
    return _style(fig, "Distribution of overall ratings", 360)


def fig_sentiment_donut(p: Profile) -> go.Figure:
    fig = go.Figure(go.Pie(labels=SENTIMENTS, values=[p.sent_counts[k] for k in SENTIMENTS], hole=0.58,
                           marker=dict(colors=[SENT_COLORS[k] for k in SENTIMENTS]), sort=False,
                           textinfo="label+percent", textfont=dict(color="white", size=13)))
    fig.update_layout(showlegend=False, annotations=[dict(text=f"{p.n_comments}<br>comments", showarrow=False,
                                                          font=dict(size=14, color=INK))])
    return _style(fig, "Sentiment distribution", 360)


def fig_compound_hist(p: Profile) -> go.Figure:
    d = p.data[p.data["Sentiment"].notna()]
    fig = go.Figure()
    for lab in SENTIMENTS:
        fig.add_trace(go.Histogram(x=d.loc[d["Sentiment"] == lab, "Compound"], name=lab, marker_color=SENT_COLORS[lab],
                                   xbins=dict(start=-1, end=1, size=0.1)))
    fig.update_layout(barmode="stack", bargap=0.05)
    fig.add_vline(x=POS_T, line_dash="dot", line_color=MUTED)
    fig.add_vline(x=NEG_T, line_dash="dot", line_color=MUTED)
    fig.update_xaxes(range=[-1, 1], title="VADER compound score (-1 = very negative, +1 = very positive)")
    fig.update_yaxes(title="Comments")
    return _style(fig, "Distribution of compound scores", 360)


def fig_themes(p: Profile) -> go.Figure | None:
    t = p.themes[p.themes["Mentions"] >= 1]
    if t.empty:
        return None
    t = t.sort_values("Mentions")
    fig = go.Figure()
    for status, color in [("Strength", SENT_COLORS["Positive"]), ("Mixed / neutral", SENT_COLORS["Neutral"]),
                          ("Concern", SENT_COLORS["Negative"])]:
        s = t[t["Status"] == status]
        if len(s):
            fig.add_bar(y=s["Theme"], x=s["Mentions"], orientation="h", name=status, marker_color=color,
                        customdata=s["Avg Compound"], text=s["Mentions"], textposition="outside", cliponaxis=False,
                        hovertemplate="%{y}<br>Mentions: %{x}<br>Avg compound: %{customdata:+.2f}<extra></extra>")
    fig.update_xaxes(title="Number of comments mentioning the theme", rangemode="tozero")
    fig.update_yaxes(automargin=True)
    return _style(fig, "Detected feedback themes (coloured by sentiment)", 130 + 40 * len(t))


def fig_keywords(terms: list, title: str, color: str) -> go.Figure | None:
    if not terms:
        return None
    terms = terms[::-1]
    fig = go.Figure(go.Bar(x=[c for _, c in terms], y=[w for w, _ in terms], orientation="h", marker_color=color,
                           text=[c for _, c in terms], textposition="outside", cliponaxis=False))
    fig.update_xaxes(title="Comments containing the word", rangemode="tozero")
    fig.update_yaxes(automargin=True)
    return _style(fig, title, 110 + 30 * len(terms))


# =====================================================================================
# 9. PDF REPORT  (ReportLab - charts are drawn natively, no extra image libraries needed)
# =====================================================================================
def pdf_safe(text) -> str:
    """Built-in PDF fonts are Windows-1252: replace characters they cannot draw, then XML-escape."""
    t = str(text).replace("–", "-").replace("—", "-").replace("’", "'").replace("‘", "'")
    t = t.replace("“", '"').replace("”", '"').replace("…", "...")
    t = t.encode("cp1252", "replace").decode("cp1252")
    return html.escape(t, quote=False)


def chart_text(text) -> str:
    """Chart labels are drawn as plain text (not Paragraph markup): only fix the font encoding."""
    return str(text).replace("\u2013", "-").replace("\u2014", "-").encode("cp1252", "replace").decode("cp1252")


def fmt(v, spec: str = ".2f") -> str:
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else format(v, spec)


def _pdf_styles():
    base = getSampleStyleSheet()
    return dict(
        title=ParagraphStyle("t", parent=base["Title"], fontSize=20, textColor=rl_colors.HexColor(PRIMARY), alignment=0,
                             spaceAfter=2),
        sub=ParagraphStyle("s", parent=base["Normal"], fontSize=9.5, textColor=rl_colors.HexColor(MUTED)),
        h2=ParagraphStyle("h2", parent=base["Heading2"], fontSize=13, textColor=rl_colors.HexColor(INK),
                          spaceBefore=12, spaceAfter=4, keepWithNext=1),
        body=ParagraphStyle("b", parent=base["Normal"], fontSize=9.5, leading=13),
        cell=ParagraphStyle("c", parent=base["Normal"], fontSize=8.5, leading=10.5),
        cellb=ParagraphStyle("cb", parent=base["Normal"], fontSize=8.5, leading=10.5, fontName="Helvetica-Bold",
                             textColor=rl_colors.white),
        small=ParagraphStyle("sm", parent=base["Normal"], fontSize=7.5, leading=9.5, textColor=rl_colors.HexColor(MUTED)),
    )


def _pdf_table(rows, widths, styles, header=True) -> Table:
    data = [[Paragraph(pdf_safe(c), styles["cellb" if (header and i == 0) else "cell"]) for c in r]
            for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    st_cmds = [("GRID", (0, 0), (-1, -1), 0.4, rl_colors.HexColor("#C9D1E0")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
               ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        st_cmds += [("BACKGROUND", (0, 0), (-1, 0), rl_colors.HexColor(PRIMARY)),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [rl_colors.white, rl_colors.HexColor("#F3F5FB")])]
    t.setStyle(TableStyle(st_cmds))
    return t


def _bar_chart_h(labels: list[str], values: list[float], colors_: list[str], vmax: float = SCALE_MAX) -> Drawing:
    h = 30 + 22 * len(labels)
    d = Drawing(480, h, hAlign="LEFT")
    c = HorizontalBarChart()
    c.x, c.y, c.width, c.height = 150, 10, 290, h - 20
    c.data = [list(reversed(values))]
    c.categoryAxis.categoryNames = [chart_text(x) for x in reversed(labels)]
    c.categoryAxis.labels.fontSize = 8
    c.categoryAxis.labels.fontName = "Helvetica"
    c.valueAxis.labels.fontName = "Helvetica"
    c.barLabels.fontName = "Helvetica"
    c.categoryAxis.labels.boxAnchor = "e"
    c.categoryAxis.labels.dx = -4
    c.valueAxis.valueMin, c.valueAxis.valueMax, c.valueAxis.valueStep = 0, vmax, 2
    c.valueAxis.labels.fontSize = 8
    c.barLabelFormat = "%.2f"
    c.barLabels.fontSize = 8
    c.barLabels.nudge = 12
    c.bars.strokeColor = None
    for i, col in enumerate(reversed(colors_)):
        c.bars[(0, i)].fillColor = rl_colors.HexColor(col)
    d.add(c)
    return d


def _sentiment_chart(p: Profile) -> Drawing:
    d = Drawing(300, 130, hAlign="LEFT")
    c = VerticalBarChart()
    c.x, c.y, c.width, c.height = 40, 20, 230, 90
    c.data = [[p.sent_counts[k] for k in SENTIMENTS]]
    c.categoryAxis.categoryNames = SENTIMENTS
    c.categoryAxis.labels.fontSize = 8
    c.categoryAxis.labels.fontName = "Helvetica"
    c.valueAxis.labels.fontName = "Helvetica"
    c.barLabels.fontName = "Helvetica"
    c.valueAxis.valueMin = 0
    c.valueAxis.labels.fontSize = 8
    c.barLabelFormat = "%d"
    c.barLabels.fontSize = 8
    c.barLabels.nudge = 8
    c.bars.strokeColor = None
    for i, k in enumerate(SENTIMENTS):
        c.bars[(0, i)].fillColor = rl_colors.HexColor(SENT_COLORS[k])
    d.add(c)
    return d


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(rl_colors.HexColor(MUTED))
    canvas.drawString(18 * mm, 10 * mm, "Student Feedback Analysis System - VADER sentiment + rule-based analysis (no generative AI)")
    canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
    canvas.restoreState()


def _insight_blocks(ins: dict, S: dict) -> list:
    story = [Paragraph("Key Findings", S["h2"])]
    story += [Paragraph("- " + pdf_safe(x), S["body"]) for x in ins["findings"]]
    story += [Paragraph("Strengths", S["h2"])] + [Paragraph("+ " + pdf_safe(x), S["body"]) for x in ins["strengths"]]
    story += [Paragraph("Weaknesses", S["h2"])] + [Paragraph("- " + pdf_safe(x), S["body"]) for x in ins["weaknesses"]]
    story.append(Paragraph("Improvement Suggestions (rule-based)", S["h2"]))
    rows = [["Priority", "Suggestion", "Rule that triggered it"]] + [[a, b, c] for a, b, c in ins["suggestions"]]
    story.append(_pdf_table(rows, [50, 270, 150], S))
    return story


def build_faculty_report(p: Profile, dept: Profile, rank: int, n_fac: int, ins: dict, source: str, scale: int) -> bytes:
    S = _pdf_styles()
    band, band_col = rating_band(p.overall_mean)
    story = [Paragraph("Student Feedback Analysis Report", S["title"]),
             Paragraph(f"<b>{pdf_safe(p.name)}</b>" + (f" &nbsp;|&nbsp; {pdf_safe(', '.join(p.subjects))}" if p.subjects else ""),
                       S["body"]),
             Paragraph(f"Source: {pdf_safe(source)} &nbsp;|&nbsp; Generated: {dt.datetime.now():%d %b %Y, %H:%M}", S["sub"]),
             Spacer(1, 8)]
    kp = [["Responses", "Overall average", "Rating band", "Rank", "Median", "Std dev"],
          [str(p.n), f"{p.overall_mean:.2f} / {SCALE_MAX}", band, f"{rank} of {n_fac}" if n_fac > 1 else "-",
           fmt(p.overall_median, ".1f"), "-" if p.aggregated else fmt(p.overall_std)]]
    story.append(_pdf_table(kp, [70, 85, 95, 60, 60, 60], S))
    story.append(Paragraph(f"Ratings are shown on a {SCALE_MAX}-point scale (source scale detected/selected: out of {scale}).",
                           S["small"]))

    story.append(Paragraph("Rating Statistics", S["h2"]))
    rows = [["Parameter", "Mean", "Median", "Std dev", "Min", "Max"]]
    for name, r in p.params.iterrows():
        rows.append([name, fmt(r["Mean"]), fmt(r["Median"], ".1f"), fmt(r["Std Dev"]),
                     fmt(r["Min"], ".2f" if p.aggregated else ".1f"),
                     fmt(r["Max"], ".2f" if p.aggregated else ".1f")])
    story.append(_pdf_table(rows, [170, 55, 55, 55, 50, 50], S))
    ps = p.params["Mean"].dropna()
    if len(ps):
        story += [Spacer(1, 6), _bar_chart_h(list(ps.index), list(ps.values),
                                            ["#12805C" if v >= STRENGTH_MIN else "#A86400" if v >= WEAK_MAX else "#B91C1C"
                                             for v in ps.values])]

    story.append(Paragraph("Sentiment Analysis (VADER)", S["h2"]))
    if p.n_comments:
        rows = [["Sentiment", "Comments", "Share"]] + [[k, str(p.sent_counts[k]), f"{p.sent_pct[k]:.1f}%"] for k in SENTIMENTS]
        rows.append(["Mean compound score", f"{p.mean_compound:+.3f}", f"{p.n_comments} comments analysed"])
        story.append(KeepTogether([_pdf_table(rows, [150, 80, 140], S), Spacer(1, 4), _sentiment_chart(p)]))
        story.append(Paragraph(f"Labels use VADER's standard thresholds: compound >= {POS_T} Positive, <= {NEG_T} Negative, "
                               "otherwise Neutral.", S["small"]))
    else:
        story.append(Paragraph("No written comments were available.", S["body"]))

    t = p.themes[p.themes["Mentions"] >= 1]
    if len(t):
        story.append(Paragraph("Common Feedback Themes", S["h2"]))
        rows = [["Theme", "Comments", "Avg compound", "Status"]] + [
            [r.Theme, str(r.Mentions), f"{r._3:+.2f}", r.Status] for r in t.itertuples()]
        story.append(_pdf_table(rows, [190, 65, 85, 90], S))
    if p.keywords or p.phrases:
        story.append(Spacer(1, 5))
    if p.keywords:
        story.append(Paragraph("Top keywords: " + pdf_safe(", ".join(f"{w} ({c})" for w, c in p.keywords)), S["body"]))
    if p.phrases:
        story.append(Paragraph("Common phrases: " + pdf_safe(", ".join(f"{w} ({c})" for w, c in p.phrases)), S["body"]))

    story += _insight_blocks(ins, S)

    if p.top_pos or p.top_neg:
        story.append(Paragraph("Representative Comments", S["h2"]))
        rows = [["Type", "Comment", "Compound"]] + [["Positive", c, f"{v:+.2f}"] for c, v in p.top_pos] + \
               [["Negative", c, f"{v:+.2f}"] for c, v in p.top_neg]
        story.append(_pdf_table(rows, [55, 340, 60], S))

    story += [Paragraph("Method and Limitations", S["h2"]),
              Paragraph("Sentiment is computed with the VADER lexicon/rule model (English text), extended with a small "
                        "education vocabulary. Themes come from keyword matching and recommendations from IF-THEN rules on "
                        "ratings and themes. No machine-learning model was trained and no generative AI was used. Results "
                        "are indicative, can miss sarcasm, and are less reliable with few responses.", S["small"])]
    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=18 * mm,
                      title=f"Feedback report - {p.name}").build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buf.getvalue()


def build_overview_report(dept: Profile, profiles: dict, ins: dict, source: str, scale: int) -> bytes:
    S = _pdf_styles()
    ranked = sorted(profiles.values(), key=lambda p: p.overall_mean, reverse=True)
    story = [Paragraph("Student Feedback Analysis Report - All Faculty", S["title"]),
             Paragraph(f"Source: {pdf_safe(source)} &nbsp;|&nbsp; Generated: {dt.datetime.now():%d %b %Y, %H:%M}", S["sub"]),
             Spacer(1, 8)]
    kp = [["Responses", "Faculty", "Dept. average", "Positive comments", "Mean compound"],
          [str(dept.n), str(len(profiles)), f"{dept.overall_mean:.2f} / {SCALE_MAX}",
           f"{dept.sent_pct['Positive']:.0f}%" if dept.n_comments else "-",
           f"{dept.mean_compound:+.2f}" if dept.n_comments else "-"]]
    story.append(_pdf_table(kp, [80, 60, 90, 110, 90], S))
    story.append(Paragraph(f"Ratings shown on a {SCALE_MAX}-point scale (source scale: out of {scale}).", S["small"]))
    story.append(Paragraph("Faculty Ranking", S["h2"]))
    rows = [["#", "Faculty", "Responses", "Average", "Band", "% Pos", "% Neg"]]
    for i, p in enumerate(ranked, 1):
        rows.append([str(i), p.name, str(p.n), f"{p.overall_mean:.2f}", rating_band(p.overall_mean)[0],
                     f"{p.sent_pct['Positive']:.0f}%" if p.n_comments else "-",
                     f"{p.sent_pct['Negative']:.0f}%" if p.n_comments else "-"])
    story.append(_pdf_table(rows, [25, 150, 60, 55, 95, 45, 45], S))
    story += [Spacer(1, 6), _bar_chart_h([p.name for p in ranked], [p.overall_mean for p in ranked],
                                         [rating_band(p.overall_mean)[1] for p in ranked])]
    story.append(Paragraph("Department-wide Rating Statistics", S["h2"]))
    rows = [["Parameter", "Mean", "Median", "Std dev"]] + [
        [n, fmt(r["Mean"]), fmt(r["Median"], ".1f"), fmt(r["Std Dev"])]
        for n, r in dept.params.iterrows()]
    story.append(_pdf_table(rows, [200, 70, 70, 70], S))
    t = dept.themes[dept.themes["Mentions"] >= 1]
    if len(t):
        story.append(Paragraph("Department-wide Feedback Themes", S["h2"]))
        rows = [["Theme", "Comments", "Avg compound", "Status"]] + [
            [r.Theme, str(r.Mentions), f"{r._3:+.2f}", r.Status] for r in t.itertuples()]
        story.append(_pdf_table(rows, [190, 65, 85, 90], S))
    story += _insight_blocks(ins, S)
    story += [Paragraph("Method and Limitations", S["h2"]),
              Paragraph("VADER sentiment (English), keyword/theme detection and IF-THEN rules. No trained ML model or "
                        "generative AI. Indicative results only.", S["small"])]
    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=18 * mm,
                      title="Feedback report - All faculty").build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buf.getvalue()


# =====================================================================================
# 10. STREAMLIT UI
# =====================================================================================
CSS = """
<style>
.block-container{padding-top:1.4rem;max-width:1320px}
.hero{background:linear-gradient(135deg,#1E2A78 0%,#3B5BDB 100%);padding:1.3rem 1.6rem;border-radius:16px;margin-bottom:1rem}
.hero h1{color:#fff !important;font-size:1.75rem;margin:0;padding:0}
.hero p{color:#E6EBFF !important;margin:.3rem 0 0;font-size:.98rem}
.chip{display:inline-block;background:rgba(255,255,255,.16);border:1px solid rgba(255,255,255,.4);color:#fff;
 border-radius:999px;padding:.15rem .75rem;margin:.65rem .4rem 0 0;font-size:.8rem}
.kpi-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:.8rem;margin:.4rem 0 1rem}
.kpi{background:#fff;border:1px solid #DDE3EE;border-radius:14px;padding:.85rem 1rem;box-shadow:0 1px 2px rgba(16,24,40,.05)}
.kpi .label{color:#5B6472;font-size:.74rem;text-transform:uppercase;letter-spacing:.05em;font-weight:600}
.kpi .value{color:#1F2937;font-size:1.6rem;font-weight:700;line-height:1.25}
.kpi .sub{color:#5B6472;font-size:.8rem}
.card-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:.9rem;margin:.4rem 0 1rem}
.icard{background:#fff;border:1px solid #DDE3EE;border-radius:14px;padding:1rem 1.1rem;color:#1F2937}
.icard h4{margin:0 0 .5rem;font-size:1rem;color:#1F2937}
.icard ul{margin:0;padding-left:1.1rem} .icard li{margin:.3rem 0;font-size:.93rem;line-height:1.4;color:#1F2937}
.icard.good{border-top:4px solid #1B9E77} .icard.bad{border-top:4px solid #D1495B} .icard.info{border-top:4px solid #3B5BDB}
.pill{display:inline-block;border-radius:6px;padding:0 .45rem;font-size:.72rem;font-weight:700;color:#fff;margin-right:.35rem}
.pill.High{background:#B91C1C} .pill.Medium{background:#A86400} .pill.Low{background:#4B5563}
.rule{color:#5B6472;font-size:.78rem}
.quote{background:#fff;border:1px solid #DDE3EE;border-left:4px solid #8A94A6;border-radius:10px;padding:.6rem .8rem;
 margin:.4rem 0;color:#1F2937;font-size:.92rem}
.quote small{color:#5B6472}
.note{background:#EEF2FF;border:1px solid #C7D2FE;border-radius:10px;padding:.6rem .85rem;color:#1F2937;font-size:.88rem;margin:.4rem 0 .8rem}
</style>
"""


def esc(x) -> str:
    return html.escape(str(x))


def stretch(fn, *args, **kwargs):
    """Call a Streamlit widget so it fills the width on both old and new Streamlit versions."""
    for extra in ({"width": "stretch"}, {"use_container_width": True}, {}):
        try:
            return fn(*args, **kwargs, **extra)
        except Exception:
            continue
    return fn(*args, **kwargs)


def show(fig: go.Figure | None, key: str | None = None):
    if fig is None:
        return
    for extra in ({"width": "stretch"}, {"use_container_width": True}, {}):
        try:
            st.plotly_chart(fig, theme=None, key=key, config={"displaylogo": False}, **extra)
            return
        except Exception:
            continue


def kpis(items: list[tuple]):
    cells = "".join(f'<div class="kpi"><div class="label">{esc(l)}</div>'
                    f'<div class="value" style="color:{c or INK}">{esc(v)}</div><div class="sub">{esc(s)}</div></div>'
                    for l, v, s, c in items)
    st.markdown(f'<div class="kpi-grid">{cells}</div>', unsafe_allow_html=True)


def list_card(title: str, items: list[str], kind: str) -> str:
    lis = "".join(f"<li>{esc(i)}</li>" for i in items)
    return f'<div class="icard {kind}"><h4>{esc(title)}</h4><ul>{lis}</ul></div>'


def render_insights(ins: dict, caption: str):
    st.markdown(f'<div class="card-grid">{list_card("Key findings", ins["findings"], "info")}'
                f'{list_card("Strengths", ins["strengths"], "good")}'
                f'{list_card("Weaknesses", ins["weaknesses"], "bad")}</div>', unsafe_allow_html=True)
    lis = "".join(f'<li><span class="pill {a}">{a}</span>{esc(b)}<div class="rule">{esc(c)}</div></li>'
                  for a, b, c in ins["suggestions"])
    st.markdown(f'<div class="icard info"><h4>Improvement suggestions</h4><ul>{lis}</ul></div>', unsafe_allow_html=True)
    st.caption(caption)


def quotes(items: list, color: str):
    for text, comp in items:
        st.markdown(f'<div class="quote" style="border-left-color:{color}">{esc(text)} <small>(compound {comp:+.2f})</small></div>',
                    unsafe_allow_html=True)


def hero():
    st.markdown(f"""<div class="hero"><h1>{APP_TITLE}</h1>
<p>Upload faculty feedback from your college portal and get ratings, sentiment, themes and improvement ideas.</p>
<span class="chip">VADER sentiment analysis</span><span class="chip">Keyword extraction</span>
<span class="chip">Theme detection</span><span class="chip">Rule-based recommendations</span></div>""",
                unsafe_allow_html=True)


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_").lower() or "report"


@st.cache_data(show_spinner="Extracting data from the uploaded file(s)...")
def parse_files(payload: tuple) -> tuple[pd.DataFrame, list[str]]:
    named, notes = [], []
    for name, data in payload:
        tables, n = read_raw_tables(name, data)
        notes += n
        for label, raw in tables:
            tidy = tidy_table(raw)
            if tidy is not None:
                named.append((label, tidy))
    df, more = combine_tables(named)
    return df, notes + more


def render_model_info(dept_ready: bool):
    st.subheader("AI Analysis & Model Information")
    st.markdown('<div class="note"><b>Transparency:</b> this application does <b>not</b> train a machine-learning model and does '
                '<b>not</b> use generative AI / large language models. It combines a pre-built lexicon-based sentiment model '
                '(VADER) with classic NLP techniques and a hand-written rule-based expert system. Everything runs locally and '
                'gives the same result every time.</div>', unsafe_allow_html=True)
    st.markdown("""
| Step | Technique | Type | Purpose in this app |
|---|---|---|---|
| 1 | Header-row and column detection | Heuristic rules | Finds the table, faculty names, comments and rating columns in Excel / CSV / PDF |
| 2 | **VADER Sentiment Analysis** | Lexicon + rule-based model (pre-built, English) | Gives each comment a compound score from -1 to +1 and a Positive / Neutral / Negative label |
| 3 | Domain lexicon extension | Hand-assigned word scores | Teaches VADER education words such as *outdated*, *rushed*, *approachable* |
| 4 | Keyword extraction | Stop-word removal + document frequency | Shows the words and two-word phrases used most often |
| 5 | Theme detection | Keyword / regular-expression lexicon, clause-level scoring | Finds recurring topics (clarity, pace, labs ...) and how students feel about each |
| 6 | Recommendation engine | IF-THEN rules on ratings, sentiment, themes | Creates strengths, weaknesses and suggestions, each showing the rule that fired |
""")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**How VADER works.** VADER looks up every word in a dictionary of human-rated sentiment scores and adjusts "
                    "them with rules for negation (*not clear*), intensifiers (*very good*), capital letters, punctuation (!) "
                    "and the word *but*. The summed score is normalised to the **compound score**:")
        st.latex(r"\text{compound} = \frac{x}{\sqrt{x^{2}+15}}")
        st.markdown(f"Label rule: compound ≥ **{POS_T}** → Positive; ≤ **{NEG_T}** → Negative; otherwise Neutral.")
    with c2:
        st.markdown("**Not used:** trained classifiers (Naive Bayes, SVM, BERT ...), deep learning, ChatGPT-style generation, "
                    "online APIs.")
        st.markdown("**Limitations:** English text only; sarcasm and spelling mistakes can fool the lexicon; themes depend on "
                    "the keyword list; rules and thresholds are heuristics, not learned values; small samples are unreliable.")
    with st.expander("Rule-engine thresholds (all editable in the constants at the top of app.py)"):
        st.markdown(f"""
- Rating band: Excellent ≥ {BAND_EXCELLENT}, Very Good ≥ {BAND_VERY_GOOD}, Good ≥ {BAND_GOOD}, Needs Improvement ≥ {BAND_NEEDS}, else Critical
- **R1** parameter average < {CRITICAL_MAX} → high-priority issue  |  **R2** < {WEAK_MAX} → medium-priority weakness
- **R3** parameter ≥ {BELOW_DEPT_GAP} below the department average → low-priority note
- **R4** negative comments ≥ {NEG_SHARE_HIGH:.0%} → high-priority issue  |  positive comments ≥ {POS_SHARE_HIGH:.0%} → strength
- **R5 / R6** rating and comment sentiment disagree → flag for review
- **R7** theme with ≥ {MIN_THEME_MENTIONS} mentions and average compound ≤ {THEME_CONCERN} → concern (≥ {THEME_STRENGTH} → strength)
- **R8** rating standard deviation ≥ {HIGH_SPREAD_STD} → divided opinions  |  fewer than {MIN_RESPONSES} responses → low-sample warning
""")
    with st.expander("Domain words added to the VADER lexicon"):
        stretch(st.dataframe, pd.DataFrame(sorted(DOMAIN_LEXICON.items()), columns=["Word", "Valence (-4 to +4)"]),
                hide_index=True)
    with st.expander("Theme keyword lists"):
        stretch(st.dataframe, pd.DataFrame({"Theme": list(THEME_TERMS),
                                            "Keywords (regex)": [", ".join(v) for v in THEME_TERMS.values()]}),
                hide_index=True)

    st.markdown("#### Try the analyzer")
    text = st.text_area("Type a sample comment", "The labs were great but the pace was too fast.", height=80)
    if text.strip():
        sia = get_analyzer()
        sc = sia.polarity_scores(text)
        a, b, c, d = st.columns(4)
        a.metric("Compound", f"{sc['compound']:+.3f}")
        b.metric("Label", classify(sc["compound"]))
        c.metric("Pos / Neu / Neg", f"{sc['pos']:.2f} / {sc['neu']:.2f} / {sc['neg']:.2f}")
        d.metric("Themes found", len({t for cl in split_clauses(text) for t in detect_themes(cl)}))
        rows = [{"Clause": cl, "Compound": round(sia.polarity_scores(cl)["compound"], 3),
                 "Themes": ", ".join(detect_themes(cl)) or "-"} for cl in split_clauses(text)]
        if rows:
            stretch(st.dataframe, pd.DataFrame(rows), hide_index=True)


def welcome():
    st.markdown('<div class="icard info"><h4>Get started</h4><ul>'
                '<li>Upload one or more feedback files (<b>.xlsx, .xls, .csv or .pdf</b>) using the sidebar.</li>'
                '<li>The app finds the faculty, rating and comment columns automatically - you can correct them in the sidebar.</li>'
                '<li>Pick <b>All Faculty</b> or a single teacher, explore the charts and download the PDF report.</li>'
                '<li>No files yet? Tick <b>Use fictional sample data</b> in the sidebar.</li></ul></div>', unsafe_allow_html=True)
    try:
        import sample_data
        st.markdown("##### Sample files to try the upload")
        c1, c2, c3 = st.columns(3)
        c1.download_button("sample_feedback.xlsx", sample_data.xlsx_bytes(), "sample_feedback.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        c2.download_button("sample_feedback.pdf", sample_data.pdf_bytes(), "sample_feedback.pdf", "application/pdf")
        c3.download_button("sample_feedback.csv", sample_data.csv_bytes(), "sample_feedback.csv", "text/csv")
    except Exception:
        pass


def comments_tab(p: Profile):
    d = p.data[p.data["Sentiment"].notna()].copy()
    if d.empty:
        st.info("No written comments available for this selection.")
        return
    c1, c2, c3 = st.columns([2, 2, 3])
    sel = c1.multiselect("Sentiment", SENTIMENTS, default=SENTIMENTS, key=f"f_sent_{p.name}")
    themes = sorted({t for ts in d["Themes"] for t in ts})
    th = c2.multiselect("Theme", themes, key=f"f_theme_{p.name}")
    q = c3.text_input("Search text", key=f"f_q_{p.name}")
    d = d[d["Sentiment"].isin(sel)]
    if th:
        d = d[d["Themes"].map(lambda ts: any(t in ts for t in th))]
    if q:
        d = d[d["Comment"].str.contains(q, case=False, regex=False)]
    view = pd.DataFrame({"Comment": d["Comment"], "Compound": d["Compound"].round(3), "Sentiment": d["Sentiment"],
                         "Themes": d["Themes"].map(", ".join)}).sort_values("Compound", ascending=False)
    colors = {k: f"color:{v};font-weight:600" for k, v in SENT_COLORS.items()}
    styled = view.style.map(lambda v: colors.get(v, ""), subset=["Sentiment"])
    st.caption(f"{len(view)} comments shown")
    stretch(st.dataframe, styled, hide_index=True, height=420)
    st.download_button("Download analysed comments (CSV)", view.to_csv(index=False).encode("utf-8"),
                       f"comments_{slug(p.name)}.csv", "text/csv", key=f"dl_c_{p.name}")


def faculty_view(p: Profile, dept: Profile, rank: int, n_fac: int, params: list[str], source: str, scale: int):
    band, col = rating_band(p.overall_mean)
    ins = generate_insights(p, dept, rank, n_fac)
    left, right = st.columns([3, 1])
    left.markdown(f"### {esc(p.name)}")
    if p.subjects:
        left.caption("Subject: " + ", ".join(p.subjects))
    pdf = build_faculty_report(p, dept, rank, n_fac, ins, source, scale)
    with right:
        stretch(st.download_button, "Download PDF report", pdf, f"feedback_report_{slug(p.name)}.pdf", "application/pdf",
                key=f"dl_pdf_{p.name}", type="primary")
    kpis([("Responses", p.n, f"{p.n_comments} with comments", None),
          ("Average rating", f"{p.overall_mean:.2f} / {SCALE_MAX}", "weighted by respondents" if p.aggregated else f"median {p.overall_median:.1f}", col),
          ("Rating band", band, f"rank {rank} of {n_fac}" if n_fac > 1 else "single faculty", col),
          ("Positive comments", f"{p.sent_pct['Positive']:.0f}%" if p.n_comments else "-", "VADER", SENT_COLORS["Positive"]),
          ("Negative comments", f"{p.sent_pct['Negative']:.0f}%" if p.n_comments else "-", "VADER", SENT_COLORS["Negative"]),
          ("Mean compound", f"{p.mean_compound:+.2f}" if p.n_comments else "-", "-1 to +1", None)])
    if p.n < MIN_RESPONSES:
        st.warning(f"Only {p.n} responses - results may not be reliable.")

    t1, t2, t3, t4, t5 = st.tabs(["Ratings", "Sentiment", "Themes & Keywords", "AI Findings", "Comments"])
    with t1:
        radar = fig_radar(p, dept if n_fac > 1 else None)
        c1, c2 = st.columns(2)
        with c1:
            show(fig_params(p, dept if n_fac > 1 else None), f"params_{p.name}")
        with c2:
            if radar is not None:
                show(radar, f"radar_{p.name}")
            elif not p.aggregated:
                show(fig_rating_dist(p), f"dist_{p.name}")
        st.markdown("**Rating statistics**" + (" (weighted by respondents)" if p.aggregated else ""))
        tbl = p.params.round(2)
        tbl.index.name = "Parameter"
        if p.aggregated:
            tbl = tbl[["Count", "Mean", "Min", "Max"]].rename(columns={"Count": "Students"})
        if p.aggregated:
            stretch(st.dataframe, tbl, height=min(420, 45 + 36 * len(tbl)))
        else:
            c3, c4 = st.columns(2)
            with c3:
                if radar is not None:
                    show(fig_rating_dist(p), f"dist_{p.name}")
            with c4:
                stretch(st.dataframe, tbl, height=min(380, 45 + 36 * len(tbl)))
    with t2:
        if not p.n_comments:
            st.info("No written comments were found - sentiment analysis needs a comments column.")
        else:
            c1, c2 = st.columns(2)
            with c1:
                show(fig_sentiment_donut(p), f"donut_{p.name}")
            with c2:
                show(fig_compound_hist(p), f"hist_{p.name}")
            st.markdown("**Most positive comments**")
            quotes(p.top_pos or [("No clearly positive comments", 0.0)], SENT_COLORS["Positive"])
            st.markdown("**Most negative comments**")
            quotes(p.top_neg or [("No clearly negative comments", 0.0)], SENT_COLORS["Negative"])
    with t3:
        if not p.n_comments:
            st.info("No written comments were found.")
        else:
            c1, c2 = st.columns([3, 2])
            with c1:
                fig = fig_themes(p)
                show(fig, f"themes_{p.name}") if fig else st.info("No recurring themes detected.")
            with c2:
                show(fig_keywords(p.keywords, "Top keywords", PRIMARY), f"kw_{p.name}")
            c3, c4, c5 = st.columns(3)
            c3.markdown("**Common phrases**")
            c3.write(", ".join(f"{w} ({c})" for w, c in p.phrases) or "-")
            c4.markdown("**Words in positive comments**")
            c4.write(", ".join(f"{w} ({c})" for w, c in p.pos_keywords) or "-")
            c5.markdown("**Words in negative comments**")
            c5.write(", ".join(f"{w} ({c})" for w, c in p.neg_keywords) or "-")
    with t4:
        render_insights(ins, "Generated by the rule-based engine described in the AI Analysis tab - not by a generative AI model.")
    with t5:
        comments_tab(p)


def overview_view(dept: Profile, profiles: dict, params: list[str], source: str, scale: int):
    ranked = sorted(profiles.values(), key=lambda p: p.overall_mean, reverse=True)
    best, worst = ranked[0], ranked[-1]
    attention = [p.name for p in ranked if p.overall_mean < WEAK_MAX or (p.n_comments and p.sent_pct["Negative"] / 100 >= NEG_SHARE_HIGH)]
    ins = generate_insights(dept)
    ins["findings"].insert(1, f"Highest rated faculty: {best.name} ({best.overall_mean:.2f}); lowest: {worst.name} ({worst.overall_mean:.2f}).")
    ins["findings"].append("Faculty needing attention (low rating or many negative comments): " + (", ".join(attention) or "none") + ".")
    left, right = st.columns([3, 1])
    left.markdown("### All Faculty - overview")
    pdf = build_overview_report(dept, profiles, ins, source, scale)
    with right:
        stretch(st.download_button, "Download PDF report", pdf, "feedback_report_all_faculty.pdf", "application/pdf",
                key="dl_pdf_all", type="primary")
    _, col = rating_band(dept.overall_mean)
    kpis([("Responses", dept.n, f"{dept.n_comments} with comments", None),
          ("Faculty", len(profiles), "in this file", None),
          ("Department average", f"{dept.overall_mean:.2f} / {SCALE_MAX}", rating_band(dept.overall_mean)[0], col),
          ("Positive comments", f"{dept.sent_pct['Positive']:.0f}%" if dept.n_comments else "-", "VADER", SENT_COLORS["Positive"]),
          ("Negative comments", f"{dept.sent_pct['Negative']:.0f}%" if dept.n_comments else "-", "VADER", SENT_COLORS["Negative"]),
          ("Need attention", len(attention), "faculty", "#B91C1C" if attention else "#12805C")])
    t1, t2, t3, t4, t5 = st.tabs(["Ranking", "Compare", "Themes & Keywords", "AI Findings", "Data"])
    with t1:
        show(fig_ranking(profiles, dept.overall_mean), "rank_all")
        rows = [{"Rank": i, "Faculty": p.name, "Responses": p.n, "Avg rating": round(p.overall_mean, 2),
                 "Band": rating_band(p.overall_mean)[0],
                 "% Positive": round(p.sent_pct["Positive"], 1), "% Neutral": round(p.sent_pct["Neutral"], 1),
                 "% Negative": round(p.sent_pct["Negative"], 1),
                 "Mean compound": round(p.mean_compound, 3) if p.n_comments else None}
                for i, p in enumerate(ranked, 1)]
        stretch(st.dataframe, pd.DataFrame(rows), hide_index=True)
    with t2:
        show(fig_heatmap(profiles, params), "heat_all")
        c1, c2 = st.columns(2)
        with c1:
            if dept.n_comments:
                show(fig_sentiment_stack(profiles), "stack_all")
        with c2:
            if dept.n_comments:
                show(fig_rating_vs_sentiment(profiles), "scatter_all")
    with t3:
        if not dept.n_comments:
            st.info("No written comments were found.")
        else:
            c1, c2 = st.columns([3, 2])
            with c1:
                show(fig_themes(dept), "themes_all")
            with c2:
                show(fig_keywords(dept.keywords, "Top keywords (all faculty)", PRIMARY), "kw_all")
            show(fig_theme_matrix(profiles), "theme_matrix")
    with t4:
        render_insights(ins, "Department-level findings from the rule-based engine (see AI Analysis tab). Not generative AI.")
    with t5:
        comments_tab(dept)


def main():
    st.set_page_config(page_title=APP_TITLE, page_icon="🎓", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    hero()

    with st.sidebar:
        st.header("1. Upload feedback")
        files = st.file_uploader("Excel, CSV or PDF files", type=["xlsx", "xls", "xlsm", "csv", "pdf"],
                                 accept_multiple_files=True)
        use_sample = st.checkbox("Use fictional sample data", value=False,
                                 help="Loads the built-in demo dataset (sample_data.py).")
        scale_mode = st.selectbox("Rating scale", ["Auto", "5", "10"], help="Scale of the uploaded file. Auto: out of 10 if any value is above 5, otherwise out of 5. All results are shown out of 10.")

    tab_dash, tab_ai = st.tabs(["Dashboard", "AI Analysis & Model Information"])
    with tab_ai:
        render_model_info(False)

    with tab_dash:
        payload, source = None, ""
        if files:
            payload = tuple((f.name, f.getvalue()) for f in files)
            source = ", ".join(f.name for f in files)
        elif use_sample:
            try:
                import sample_data
                payload, source = (("sample_feedback.xlsx", sample_data.xlsx_bytes()),), "sample_feedback.xlsx (fictional)"
            except ImportError:
                st.error("sample_data.py was not found next to app.py.")
                st.stop()
        if payload is None:
            welcome()
            return
        try:
            df, notes = parse_files(payload)
        except ValueError as e:
            st.error(str(e))
            return
        det = detect_columns(df)

        with st.sidebar:
            st.header("2. Check detected columns")
            sig = hashlib.md5("|".join(map(str, df.columns)).encode()).hexdigest()[:8]
            none = "(none)"
            cols = list(df.columns)

            def pick(label, current, key):
                opts = [none] + cols
                idx = opts.index(current) if current in opts else 0
                v = st.selectbox(label, opts, index=idx, key=f"{key}_{sig}")
                return None if v == none else v

            fac_col = pick("Faculty name column", det.faculty, "fac")
            com_col = pick("Comments column", det.comment, "com")
            sub_col = pick("Subject column (optional)", det.subject, "sub")
            resp_col = pick("Respondents column (summary reports only)", det.respondents, "resp")
            rat_cols = st.multiselect("Rating columns", [c for c in cols if c != resp_col],
                                      default=[c for c in det.ratings if c != resp_col], key=f"rat_{sig}")
            ov_opts = ["(average of rating columns)"] + rat_cols
            ov_idx = ov_opts.index(det.overall) if det.overall in ov_opts else 0
            ov_sig = hashlib.md5("|".join(rat_cols).encode()).hexdigest()[:6]
            ov_pick = st.selectbox("Overall rating column", ov_opts, index=ov_idx, key=f"ov_{sig}_{ov_sig}")
            ov_col = None if ov_pick == ov_opts[0] else ov_pick

        for n in notes:
            st.info(n)
        if not rat_cols:
            st.error("No rating columns were detected. Select them manually in the sidebar (section 2).")
            stretch(st.dataframe, df.head(20))
            return
        clean, params, info = prepare_data(df, fac_col, com_col, sub_col, rat_cols, ov_col, scale_mode, resp_col)
        if info["aggregated"]:
            st.info("Summary report detected: each row holds average scores for a group of students (see the respondents column), "
                    "so averages are weighted by respondent count. Individual ratings, rating spread and comment sentiment are "
                    "not available from this kind of file.")
        if info["filled_faculty"]:
            st.info(f"{info['filled_faculty']} blank faculty cells were filled from the row above (merged-cell export).")
        if not fac_col:
            st.warning("No faculty-name column detected - all rows are treated as one group. Select it in the sidebar if it exists.")
        scored, hits = score_comments(tuple(clean["Comment"]))
        clean = pd.concat([clean, scored], axis=1)
        non_ascii = clean["Comment"].map(lambda t: bool(t) and sum(ch.isalpha() and ord(ch) > 127 for ch in t) > 0.4 * len(t))
        if non_ascii.sum() > 0.3 * max((clean["Comment"] != "").sum(), 1):
            st.warning("Many comments do not look like English. VADER is English-only, so sentiment results may be unreliable.")
        dept, profiles = build_all_profiles(clean, hits, params, info["aggregated"])

        a, b = st.columns([2, 3])
        names = list(profiles)
        choice = a.selectbox("Select view", ["All Faculty"] + names)
        b.markdown(f'<div class="note" style="margin-top:1.7rem">Source: <b>{esc(source)}</b> &nbsp;|&nbsp; {dept.n} responses '
                   f'&nbsp;|&nbsp; {len(profiles)} faculty &nbsp;|&nbsp; {len(params)} rating parameters</div>', unsafe_allow_html=True)
        if choice == "All Faculty":
            overview_view(dept, profiles, params, source, info["scale"])
        else:
            order = sorted(profiles.values(), key=lambda p: p.overall_mean, reverse=True)
            rank = next(i for i, p in enumerate(order, 1) if p.name == choice)
            faculty_view(profiles[choice], dept, rank, len(profiles), params, source, info["scale"])


if __name__ == "__main__":
    main()
