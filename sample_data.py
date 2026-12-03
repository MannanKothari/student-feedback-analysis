"""
Fictional sample data for the Student Feedback Analysis System.

All faculty names, ratings and comments below are INVENTED for demonstration.
Run this file directly to write demo files you can upload into the app:

    python sample_data.py

It creates  sample_feedback.xlsx , sample_feedback.csv  and  sample_feedback.pdf
(the Excel and PDF files include title rows / repeated page headers, like a
real college-portal export, so you can see the extraction logic cope with them).
"""
from __future__ import annotations

import io
import random
from pathlib import Path

import pandas as pd

SEED = 42

PARAMS = [
    "Subject Knowledge",
    "Teaching Clarity",
    "Punctuality",
    "Student Interaction",
    "Syllabus Coverage",
    "Study Material",
]
RATING_COLS = PARAMS + ["Overall Rating"]

# base = typical rating (1-5, doubled to a 1-10 scale when the data is generated) for each parameter in PARAMS order
# pos / neg = themes this (fictional) teacher tends to be praised / criticised for
FACULTY = [
    dict(name="Dr. Ananya Sharma", subject="AI in Cybersecurity", n=38,
         base=[4.7, 4.6, 4.5, 4.5, 4.3, 4.4],
         pos=["knowledge", "clarity", "practical", "interaction", "content"],
         neg=["pace", "assignments"]),
    dict(name="Prof. Rohan Mehta", subject="Network Security", n=34,
         base=[4.2, 4.1, 4.3, 3.8, 4.0, 3.0],
         pos=["clarity", "punctuality", "syllabus", "behaviour"],
         neg=["material", "assignments"]),
    dict(name="Dr. Kavita Iyer", subject="Cryptography", n=32,
         base=[4.8, 3.8, 2.9, 3.7, 3.6, 3.9],
         pos=["knowledge", "content"],
         neg=["punctuality", "pace", "clarity"]),
    dict(name="Prof. Suresh Nair", subject="Ethical Hacking", n=30,
         base=[3.0, 2.6, 3.2, 2.4, 2.9, 2.7],
         pos=["behaviour"],
         neg=["clarity", "interaction", "content", "material", "practical"]),
    dict(name="Dr. Meera Kulkarni", subject="Digital Forensics", n=36,
         base=[4.3, 4.3, 4.2, 4.7, 3.6, 4.1],
         pos=["interaction", "practical", "behaviour", "clarity"],
         neg=["syllabus", "exams"]),
    dict(name="Prof. Arjun Reddy", subject="Cloud Security", n=28,
         base=[3.6, 3.4, 3.5, 3.3, 3.5, 3.4],
         pos=["knowledge", "material"],
         neg=["pace", "exams", "interaction"]),
]

POS = {
    "clarity": ["Explains concepts very clearly with good examples.",
                "The lectures are easy to understand and well structured.",
                "Complex topics are explained in a simple way."],
    "practical": ["The hands-on labs were really useful.",
                  "Practical sessions and real-world demos helped me a lot.",
                  "Loved the lab projects using real security tools."],
    "interaction": ["Always happy to answer doubts and very approachable.",
                    "Encourages questions and keeps the class interactive.",
                    "Doubt solving after class is excellent."],
    "knowledge": ["Has excellent subject knowledge and industry experience.",
                  "Very knowledgeable and an expert in the subject.",
                  "Great command over the subject."],
    "material": ["The notes and slides shared are very helpful.",
                 "Study material and reference books suggested are useful.",
                 "Slides are well prepared and easy to revise."],
    "punctuality": ["Always punctual and takes regular classes.",
                    "Classes start on time and attendance is handled well.",
                    "Very regular and never wastes class time."],
    "content": ["Course content is up to date and relevant to the industry.",
                "Good real-world examples from recent attacks.",
                "The curriculum covers the latest industry topics."],
    "behaviour": ["Very friendly, patient and supportive teacher.",
                  "Motivating and encourages us to explore more.",
                  "Polite and respectful towards every student."],
    "syllabus": ["Syllabus is covered completely before exams.",
                 "All topics were covered with good depth.",
                 "The syllabus coverage is well planned."],
    "assignments": ["Assignments are helpful and the workload is balanced.",
                    "Good assignments that improve understanding."],
    "exams": ["Tests and quizzes are fair and help in preparation.",
              "Evaluation is fair and marks are explained clearly."],
    "pace": ["The pace of teaching is just right.",
             "Good speed of teaching and enough time for revision."],
}

NEG = {
    "clarity": ["Explanations are confusing and hard to understand.",
                "Concepts are not clear and need more examples.",
                "Lectures feel unstructured and difficult to follow."],
    "pace": ["The pace is too fast to follow.",
             "Topics are rushed and the speed of teaching is too high.",
             "The teaching speed is too slow and boring."],
    "practical": ["There are too few practical sessions and lab work.",
                  "Need more hands-on demos instead of only theory."],
    "interaction": ["Doubts are not answered properly in class.",
                    "Very little interaction and questions are discouraged.",
                    "Not approachable when we ask questions."],
    "material": ["Notes and slides are not shared on time.",
                 "The study material is outdated and insufficient.",
                 "Slides are poor and reference material is missing."],
    "punctuality": ["Often comes late and cancels classes.",
                    "Classes are irregular and attendance is not handled well.",
                    "Lectures start late and many classes were cancelled."],
    "content": ["The content feels outdated and not relevant to the industry.",
                "Needs the latest topics and real-world examples.",
                "Course content is too theoretical and old."],
    "syllabus": ["Syllabus coverage is incomplete and portions are rushed at the end.",
                 "Many topics in the syllabus were left uncovered."],
    "assignments": ["Too many assignments and the workload is heavy.",
                    "Assignment deadlines are too tight."],
    "exams": ["Internal tests are very tough and marking is unclear.",
              "Evaluation is not fair and exam questions are out of syllabus."],
    "behaviour": ["Sometimes too strict and rude to students."],
}

NEUTRAL = ["Teaching is average.", "Classes are okay.", "Regular lectures, nothing special.",
           "It was fine overall."]
EMPTY = ["", "NA", "-", "No comments"]


def _clip(x: float) -> int:
    return max(1, min(10, int(round(x))))


def _lower_first(s: str) -> str:
    return s[0].lower() + s[1:]


def _clause(rng: random.Random, lib: dict, themes: list[str]) -> str:
    options = [t for t in themes if t in lib] or list(lib)
    return rng.choice(lib[rng.choice(options)])


def _comment(rng: random.Random, fac: dict, mood: float) -> str:
    if rng.random() < 0.07:
        return rng.choice(EMPTY)
    if mood > 0.35:
        text = _clause(rng, POS, fac["pos"])
        if rng.random() < 0.45:
            text += " " + _clause(rng, POS, fac["pos"])
        if rng.random() < 0.25:
            text = text[:-1] + ", but " + _lower_first(_clause(rng, NEG, fac["neg"]))
        return text
    if mood < -0.35:
        text = _clause(rng, NEG, fac["neg"])
        if rng.random() < 0.5:
            text += " " + _clause(rng, NEG, fac["neg"])
        if rng.random() < 0.2:
            text = text[:-1] + ", though " + _lower_first(_clause(rng, POS, fac["pos"]))
        return text
    if rng.random() < 0.5:
        return rng.choice(NEUTRAL)
    return (_clause(rng, POS, fac["pos"])[:-1] + ", but "
            + _lower_first(_clause(rng, NEG, fac["neg"])))


def make_dataframe(seed: int = SEED) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for fac in FACULTY:
        students = rng.sample(range(1, 61), fac["n"])
        for sid in students:
            mood = rng.gauss(0, 0.7)
            ratings = [_clip(2 * (b + 0.8 * mood + rng.gauss(0, 0.55))) for b in fac["base"]]
            overall = _clip(sum(ratings) / len(ratings) + rng.gauss(0, 0.6))
            rows.append([f"STU-{sid:03d}", "VII", fac["name"], fac["subject"],
                         *ratings, overall, _comment(rng, fac, mood)])
    cols = ["Student ID", "Semester", "Faculty Name", "Subject", *RATING_COLS, "Comments"]
    return pd.DataFrame(rows, columns=cols)


# ------------------------------------------------------------------ file writers
def csv_bytes() -> bytes:
    return make_dataframe().to_csv(index=False).encode("utf-8")


def xlsx_bytes() -> bytes:
    """Excel export with portal-style title rows above the real header."""
    df = make_dataframe()
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Feedback", index=False, startrow=4)
        ws = writer.sheets["Feedback"]
        ws["A1"] = "Student Feedback Report - Semester VII (FICTIONAL SAMPLE DATA)"
        ws["A2"] = "Department of Computer Science & Engineering | Academic Year 2026-27"
        widths = [12, 10, 22, 22] + [14] * len(RATING_COLS) + [70]
        for i, w in enumerate(widths):
            ws.column_dimensions[chr(65 + i)].width = w
    return buf.getvalue()


def pdf_bytes() -> bytes:
    """Landscape PDF table (header row repeats on every page, like a portal print-out)."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    df = make_dataframe()
    small = ParagraphStyle("small", fontName="Helvetica", fontSize=7, leading=8.5)
    head = ParagraphStyle("head", parent=small, fontName="Helvetica-Bold", fontSize=6.5,
                          textColor=colors.white, alignment=1)
    styles = getSampleStyleSheet()

    data = [[Paragraph(c, head) for c in df.columns]]
    for _, r in df.iterrows():
        data.append([Paragraph(str(v), small) for v in r.tolist()])

    widths = [46, 42, 82, 84] + [52] * len(RATING_COLS) + [190]
    table = Table(data, colWidths=widths, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#3B5BDB")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9AA5B8")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F5FB")]),
    ]))
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=landscape(A4), leftMargin=18, rightMargin=18,
                            topMargin=24, bottomMargin=24)
    doc.build([
        Paragraph("Student Feedback Report - Semester VII (FICTIONAL SAMPLE DATA)", styles["Title"]),
        Paragraph("Department of Computer Science &amp; Engineering | Academic Year 2026-27",
                  styles["Normal"]),
        Spacer(1, 8),
        table,
    ])
    return buf.getvalue()


def write_samples(folder: str | Path = ".") -> list[Path]:
    folder = Path(folder)
    out = []
    for name, data in [("sample_feedback.xlsx", xlsx_bytes()),
                       ("sample_feedback.csv", csv_bytes()),
                       ("sample_feedback.pdf", pdf_bytes())]:
        path = folder / name
        path.write_bytes(data)
        out.append(path)
    return out


if __name__ == "__main__":
    for p in write_samples(Path(__file__).parent):
        print("wrote", p)
