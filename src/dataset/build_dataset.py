"""Build the LaTeX instruction dataset from seed templates.

For each category, seed templates in ``data/templates/<category>.tex`` are
filled with randomized sample values (names, titles, topics, ...) and paired
with a natural-language prompt describing the requested document. The result
is written as JSONL with a train/val/test split.

Usage:
    python src/dataset/build_dataset.py --num-examples 600
    python src/dataset/build_dataset.py --num-examples 600 --compile-check

Each record:
    {"prompt": ..., "latex_code": ..., "category": ...,
     "complexity": "simple|medium|complex", "packages": [...],
     "compiles": true}
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.latex_utils import (  # noqa: E402
    extract_packages,
    try_compile,
    validate_latex,
)

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_DIR = ROOT / "data" / "templates"

# ---------------------------------------------------------------------------
# Sample value pools
# ---------------------------------------------------------------------------

NAMES = ["Alice Johnson", "Bob Smith", "Carol Williams", "David Brown",
         "Emma Davis", "Frank Miller", "Grace Wilson", "Henry Moore",
         "Ivy Taylor", "Jack Anderson", "Karen Thomas", "Leo Jackson"]
EMAILS = ["alice@example.com", "bob@example.com", "carol@example.com",
          "david@example.com", "emma@example.com", "frank@example.com"]
PHONES = ["+1-555-0101", "+1-555-0102", "+1-555-0103", "+44-20-7946-001"]
ADDRESSES = ["123 Main Street, Springfield", "456 Oak Avenue, Riverton",
             "789 Pine Road, Lakeside", "42 Elm Street, Fairview"]
COMPANIES = ["TechCorp", "DataWorks", "Innovate Labs", "CloudNine",
             "Quantum Systems", "BrightSoft"]
POSITIONS = ["Software Engineer", "Data Scientist", "Product Manager",
             "Research Analyst", "DevOps Engineer", "UX Designer"]
DEGREES = ["B.Sc. in Computer Science", "M.Sc. in Data Science",
           "B.Eng. in Electrical Engineering", "MBA"]
INSTITUTIONS = ["State University", "City College", "Institute of Technology",
                "National University", "Metropolitan University"]
TITLES = ["Advances in Machine Learning", "A Study of Neural Networks",
          "Efficient Algorithms for Data Processing",
          "Scalable Systems for Modern Computing",
          "Robust Methods in Statistical Learning",
          "Novel Approaches to Natural Language Processing"]
SUBTITLES = ["A Practical Overview", "Methods and Results",
             "An Empirical Study", "Recent Developments"]
TOPICS = ["machine learning", "distributed systems", "data compression",
          "compiler optimization", "computer vision", "database indexing",
          "network security", "parallel computing"]
DATASETS = ["ImageNet", "CIFAR-10", "SQuAD", "MNIST", "WikiText-103"]
KEYWORDS = ["deep learning, optimization", "scalability, reliability",
            "efficiency, accuracy", "security, privacy", "performance, robustness"]
PERIODS = ["Q1 2025", "Q4 2024", "FY 2024", "H1 2025"]
HIRING_MANAGERS = ["Ms. Sarah Lee", "Mr. James Carter", "Dr. Priya Nair",
                   "Ms. Emily Ross"]
RECIPIENTS = ["The Admissions Office", "The Department Head",
              "The Review Committee", "The Bank Manager"]
CLIENTS = ["Acme Corporation", "Globex Inc.", "Umbrella Ltd.", "Stark Industries"]
INVOICE_NUMBERS = ["INV-2025-001", "INV-2025-042", "INV-2025-117", "INV-2025-230"]
QUOTES = ["Simplicity is the soul of efficiency.",
          "The best way to predict the future is to invent it.",
          "Knowledge is power.",
          "First, solve the problem. Then, write the code."]
QUOTE_AUTHORS = ["Austin Freeman", "Alan Kay", "Francis Bacon", "John Johnson"]

SKILLS = ["Python", "Java", "C++", "SQL", "Machine Learning", "Docker",
          "Kubernetes", "React", "TensorFlow", "Git", "Linux", "AWS"]
ACHIEVEMENTS = [
    "Led a team of 5 engineers to deliver a real-time analytics platform",
    "Reduced API response times by 40\\% through caching and optimization",
    "Designed and shipped a microservices architecture serving 1M users",
    "Automated CI/CD pipelines, cutting deployment time from 2 hours to 10 minutes",
    "Improved model accuracy by 12\\% using ensemble methods",
    "Mentored 3 junior engineers who were promoted within a year",
]
SUMMARIES = [
    "Results-driven engineer with 5 years of experience building scalable systems.",
    "Passionate data scientist focused on applying machine learning to real-world problems.",
    "Detail-oriented product manager with a track record of shipping successful features.",
    "Creative problem solver with strong skills in full-stack development.",
]
GPAS = ["3.8", "3.6", "3.9", "3.5", "3.7"]
DATES = ["January 2025", "March 2025", "June 2025", "October 2025",
         "December 2025"]
EDU_DATES = ["2019 -- 2023", "2018 -- 2022", "2020 -- 2024", "2017 -- 2021"]

BODY_TEMPLATES = [
    "This section discusses {topic} in the context of modern {topic} research. "
    "We present a detailed analysis of the key challenges and propose a "
    "practical solution that addresses them effectively.",
    "In this part, we examine the fundamentals of {topic}. The discussion "
    "covers both theoretical foundations and practical considerations, "
    "highlighting the most important aspects for practitioners.",
    "We begin by reviewing the existing literature on {topic}. Previous "
    "studies have made significant progress, yet several open problems "
    "remain that motivate the present work.",
    "The following paragraphs provide an overview of {topic}, including "
    "its main components, typical use cases, and the trade-offs involved "
    "in different design choices.",
    "This section presents our findings on {topic}. The results indicate "
    "that the proposed approach outperforms existing baselines across "
    "multiple evaluation criteria.",
    "Here we describe the methodology used to study {topic}. We outline "
    "the experimental setup, the data collection process, and the "
    "evaluation protocol adopted in this work.",
]
ABSTRACT_TEMPLATES = [
    "This paper presents a novel approach to {topic} that combines "
    "theoretical analysis with extensive empirical evaluation. Our method "
    "achieves state-of-the-art performance while remaining computationally "
    "efficient.",
    "We investigate {topic} and propose a framework that addresses its "
    "main challenges. Experiments on multiple benchmarks demonstrate "
    "consistent improvements over strong baselines.",
    "In this work, we explore new directions in {topic}. We introduce a "
    "simple yet effective technique and validate it through rigorous "
    "ablation studies.",
]
CONCLUSION_TEMPLATES = [
    "In conclusion, we have presented a comprehensive study of {topic}. "
    "Our results show that the proposed approach is both effective and "
    "efficient, opening up new directions for future research.",
    "To summarize, this work contributes a solid foundation for further "
    "advances in {topic}. We believe the ideas presented here will be "
    "useful to both researchers and practitioners.",
]
BODY_LETTER_TEMPLATES = [
    "I am writing to express my strong interest in the position at "
    "{company}. With my background in {topic}, I am confident that I can "
    "contribute meaningfully to your team from day one.",
    "Having followed the work of {company} for some time, I was excited "
    "to see the opening. My experience with {topic} aligns closely with "
    "the requirements described in the job posting.",
    "I would welcome the opportunity to discuss how my skills in {topic} "
    "could benefit {company}. I am available for an interview at your "
    "convenience and can provide references upon request.",
]
REFS = [
    "Smith, J. et al. ``Advances in {topic}.'' Proc. ICML, 2023.",
    "Doe, A. and Lee, B. ``A survey of {topic} methods.'' JMLR, 2022.",
    "Garcia, M. ``Practical {topic} at scale.'' NeurIPS, 2024.",
    "Kim, S. ``Foundations of {topic}.'' Nature, 2021.",
]
RECOMMENDATIONS = [
    "Invest in additional engineering resources for the next quarter.",
    "Adopt the new monitoring dashboard across all teams.",
    "Schedule a follow-up review in six months.",
    "Expand the pilot program to the remaining regions.",
    "Formalize the documentation process for all deliverables.",
]
ITEMS = ["Consulting services", "Software license", "Hardware equipment",
         "Training workshop", "Support contract", "Design services",
         "Data processing", "Maintenance"]
CHAPTER_TITLES = ["Introduction", "Background", "Methods", "Results",
                  "Discussion", "Future Directions"]

# ---------------------------------------------------------------------------
# Prompt templates per category (use filled spec values)
# ---------------------------------------------------------------------------

PROMPTS: dict[str, list[str]] = {
    "resume": [
        "Create a professional resume for {NAME}, a {POSITION} at {COMPANY}. "
        "Include a summary, experience, education and skills sections.",
        "Write a LaTeX resume for {NAME} who works as a {POSITION} at "
        "{COMPANY}. Make it clean and one page long.",
        "Generate a resume in LaTeX for {NAME} ({POSITION}, {COMPANY}) "
        "with contact info, work experience and a skills list.",
    ],
    "research_paper": [
        "Write a LaTeX research paper titled '{TITLE}' by {AUTHOR}. "
        "Include an abstract, introduction, related work, methodology, "
        "results table and conclusion.",
        "Create a two-column style research paper on {TOPIC} with the "
        "title '{TITLE}'. Add equations and a results table.",
        "Generate a LaTeX academic paper about {TOPIC} titled '{TITLE}' "
        "with sections for introduction, methodology and conclusion.",
    ],
    "thesis": [
        "Create a LaTeX thesis titled '{TITLE}' by {AUTHOR} with a table "
        "of contents, chapters and a bibliography.",
        "Write a thesis document in LaTeX on {TOPIC} titled '{TITLE}' "
        "with an abstract, literature review and methodology chapters.",
        "Generate a report-class LaTeX thesis titled '{TITLE}' including "
        "front matter, main chapters and an appendix.",
    ],
    "report": [
        "Write a LaTeX report titled '{TITLE}' covering {TOPIC} with an "
        "executive summary, findings, a metrics table and recommendations.",
        "Create a formal LaTeX report titled '{TITLE}' for {PERIOD} with "
        "a table of contents and a recommendations section.",
        "Generate a business report in LaTeX about {TOPIC} with headers, "
        "a results table and a conclusion.",
    ],
    "presentation": [
        "Create a Beamer presentation titled '{TITLE}' by {AUTHOR} with "
        "slides for introduction, approach, results and conclusion.",
        "Make a LaTeX Beamer slide deck about {TOPIC} titled '{TITLE}' "
        "including a title slide, outline and bullet points.",
        "Generate Beamer slides titled '{TITLE}' covering {TOPIC} with "
        "an equation slide and a results table.",
    ],
    "cover_letter": [
        "Write a cover letter in LaTeX from {NAME} applying for a position "
        "at {COMPANY}, addressed to {HIRING_MANAGER}.",
        "Create a formal LaTeX cover letter for {NAME} applying to "
        "{COMPANY} for the {POSITION} role.",
        "Generate a letter-class LaTeX cover letter from {NAME} to "
        "{HIRING_MANAGER} at {COMPANY} expressing interest in {TOPIC}.",
    ],
    "formal_letter": [
        "Write a formal LaTeX letter from {NAME} to {RECIPIENT} regarding "
        "{TOPIC}.",
        "Create a formal letter in LaTeX addressed to {RECIPIENT} from "
        "{NAME} about {TOPIC}.",
        "Generate a letter-class LaTeX document: a formal letter from "
        "{NAME} to {RECIPIENT} concerning {TOPIC}.",
    ],
    "assignment": [
        "Write a LaTeX assignment titled '{TITLE}' by {NAME} with a "
        "problem statement, solution, equation and results table.",
        "Create a LaTeX homework assignment on {TOPIC} titled '{TITLE}' "
        "including a worked solution and conclusion.",
        "Generate a LaTeX assignment document titled '{TITLE}' about "
        "{TOPIC} with sections for the problem and the solution.",
    ],
    "article": [
        "Write a LaTeX article titled '{TITLE}' by {AUTHOR} about {TOPIC} "
        "with an abstract, introduction, discussion and conclusion.",
        "Create a magazine-style LaTeX article titled '{TITLE}' covering "
        "{TOPIC}, including a pull quote.",
        "Generate a LaTeX article about {TOPIC} titled '{TITLE}' with "
        "background and discussion sections.",
    ],
    "book": [
        "Create a LaTeX book titled '{TITLE}' by {AUTHOR} with front "
        "matter, three chapters and an appendix.",
        "Write a LaTeX book on {TOPIC} titled '{TITLE}' with a table of "
        "contents and chapter epigraphs.",
        "Generate a book-class LaTeX document titled '{TITLE}' about "
        "{TOPIC} with main matter chapters and back matter.",
    ],
    "poster": [
        "Create a LaTeX poster titled '{TITLE}' by {AUTHOR} about {TOPIC} "
        "with introduction, methodology, results and references sections.",
        "Make an A0 poster in LaTeX titled '{TITLE}' covering {TOPIC} "
        "with an equation and a conclusion block.",
        "Generate a poster-class LaTeX document titled '{TITLE}' on "
        "{TOPIC} with header sections for each part.",
    ],
    "invoice": [
        "Create a LaTeX invoice number {INVOICE_NUMBER} from {COMPANY} "
        "to {CLIENT} with a table of billable items and a total.",
        "Write a LaTeX invoice for {CLIENT} issued by {COMPANY} with "
        "invoice number {INVOICE_NUMBER} and payment terms.",
        "Generate an invoice in LaTeX: {COMPANY} bills {CLIENT} for "
        "services, invoice {INVOICE_NUMBER}, due {DUE_DATE}.",
    ],
}

# ---------------------------------------------------------------------------
# Spec generation
# ---------------------------------------------------------------------------

_LATEX_ESCAPES = {
    "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
    "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
}


def escape_latex(text: str) -> str:
    """Escape LaTeX special characters in a plain-text value."""
    return "".join(_LATEX_ESCAPES.get(ch, ch) for ch in text)


def make_spec(rng: random.Random) -> dict[str, str]:
    """Sample a full set of placeholder values."""
    topic = rng.choice(TOPICS)
    name = rng.choice(NAMES)
    company = rng.choice(COMPANIES)
    spec = {
        "NAME": name,
        "EMAIL": rng.choice(EMAILS),
        "PHONE": rng.choice(PHONES),
        "ADDRESS": rng.choice(ADDRESSES),
        "COMPANY": company,
        "POSITION": rng.choice(POSITIONS),
        "DEGREE": rng.choice(DEGREES),
        "INSTITUTION": rng.choice(INSTITUTIONS),
        "TITLE": rng.choice(TITLES),
        "SUBTITLE": rng.choice(SUBTITLES),
        "AUTHOR": name,
        "DATE": rng.choice(DATES),
        "TOPIC": topic,
        "DATASET": rng.choice(DATASETS),
        "KEYWORDS": rng.choice(KEYWORDS),
        "PERIOD": rng.choice(PERIODS),
        "HIRING_MANAGER": rng.choice(HIRING_MANAGERS),
        "RECIPIENT": rng.choice(RECIPIENTS),
        "RECIPIENT_ADDRESS": rng.choice(ADDRESSES),
        "CLIENT": rng.choice(CLIENTS),
        "CLIENT_ADDRESS": rng.choice(ADDRESSES),
        "INVOICE_NUMBER": rng.choice(INVOICE_NUMBERS),
        "DUE_DATE": rng.choice(DATES),
        "QUOTE": rng.choice(QUOTES),
        "QUOTE_AUTHOR": rng.choice(QUOTE_AUTHORS),
        "SUMMARY": rng.choice(SUMMARIES),
        "GPA": rng.choice(GPAS),
        "EDU_DATE": rng.choice(EDU_DATES),
        "ACCOUNT_ENDING": str(rng.randint(1000, 9999)),
    }
    for i in range(1, 6):
        spec[f"SKILL{i}"] = rng.choice(SKILLS)
    for i in range(1, 4):
        spec[f"ACHIEVEMENT{i}"] = rng.choice(ACHIEVEMENTS)
        spec[f"ITEM{i}"] = rng.choice(ITEMS)
        spec[f"QTY{i}"] = str(rng.randint(1, 10))
        spec[f"AMOUNT{i}"] = f"${rng.randint(200, 5000):,}"
        spec[f"RECOMMENDATION{i}"] = rng.choice(RECOMMENDATIONS)
        spec[f"REF{i}"] = rng.choice(REFS).format(topic=topic)
        spec[f"CHAPTER{i}_TITLE"] = rng.choice(CHAPTER_TITLES)
        spec[f"METRIC{i}_OLD"] = f"{rng.randint(100, 900)}"
        spec[f"METRIC{i}_NEW"] = f"{rng.randint(100, 900)}"
    spec["TOTAL"] = f"${rng.randint(1000, 20000):,}"
    for i in range(1, 5):
        spec[f"SECTION{i}_BODY"] = rng.choice(BODY_TEMPLATES).format(topic=topic)
    spec["ABSTRACT"] = rng.choice(ABSTRACT_TEMPLATES).format(topic=topic)
    spec["CONCLUSION"] = rng.choice(CONCLUSION_TEMPLATES).format(topic=topic)
    spec["APPENDIX_BODY"] = rng.choice(BODY_TEMPLATES).format(topic=topic)
    for i in range(1, 4):
        spec[f"BODY{i}"] = rng.choice(BODY_LETTER_TEMPLATES).format(
            company=company, topic=topic
        )
    return spec


def render(template: str, spec: dict[str, str]) -> str:
    """Substitute {{PLACEHOLDER}} values (LaTeX-escaped) into a template."""
    def repl(match: re.Match) -> str:
        key = match.group(1)
        return escape_latex(spec.get(key, key))

    return re.sub(r"\{\{(\w+)\}\}", repl, template)


def complexity_of(code: str) -> str:
    n = len(code)
    if n < 1500:
        return "simple"
    if n < 4000:
        return "medium"
    return "complex"


# ---------------------------------------------------------------------------
# Dataset construction
# ---------------------------------------------------------------------------


def build_records(
    categories: list[str],
    num_examples: int,
    seed: int,
    compile_check: bool = False,
) -> list[dict]:
    rng = random.Random(seed)
    templates = {}
    for cat in categories:
        path = TEMPLATE_DIR / f"{cat}.tex"
        if not path.exists():
            raise FileNotFoundError(f"missing template: {path}")
        templates[cat] = path.read_text(encoding="utf-8")

    records: list[dict] = []
    per_cat = max(1, num_examples // len(categories))
    for cat in categories:
        for _ in range(per_cat):
            spec = make_spec(rng)
            code = render(templates[cat], spec)
            ok, _ = validate_latex(code)
            if not ok:
                continue  # should not happen; skip broken renders
            compiles = ok
            if compile_check:
                compiles, _log = try_compile(code)
            prompt = rng.choice(PROMPTS[cat]).format(**spec)
            records.append({
                "prompt": prompt,
                "latex_code": code,
                "category": cat,
                "complexity": complexity_of(code),
                "packages": extract_packages(code),
                "compiles": compiles,
            })

    rng.shuffle(records)
    return records


def split_records(records, train_ratio, val_ratio, seed):
    rng = random.Random(seed)
    records = list(records)
    rng.shuffle(records)
    n = len(records)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    return (
        records[:n_train],
        records[n_train:n_train + n_val],
        records[n_train + n_val:],
    )


def write_jsonl(records, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-examples", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default="data/processed")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--train-ratio", type=float, default=None)
    parser.add_argument("--val-ratio", type=float, default=None)
    parser.add_argument("--compile-check", action="store_true",
                        help="actually compile each document with pdflatex")
    args = parser.parse_args()

    # Precedence: explicit CLI args > configs/dataset_config.yaml > defaults.
    categories = sorted(p.stem for p in TEMPLATE_DIR.glob("*.tex"))
    cfg = {}
    try:
        import yaml

        cfg_path = ROOT / "configs" / "dataset_config.yaml"
        if cfg_path.exists():
            cfg = yaml.safe_load(cfg_path.read_text()) or {}
    except ImportError:
        pass
    categories = cfg.get("categories", categories)
    args.num_examples = args.num_examples or cfg.get("num_examples", 600)
    args.seed = args.seed if args.seed is not None else cfg.get("seed", 42)
    args.train_ratio = args.train_ratio or cfg.get("train_ratio", 0.8)
    args.val_ratio = args.val_ratio or cfg.get("val_ratio", 0.1)

    records = build_records(
        categories, args.num_examples, args.seed, args.compile_check
    )
    train, val, test = split_records(
        records, args.train_ratio, args.val_ratio, args.seed
    )

    out = Path(args.output_dir)
    write_jsonl(train, out / "train.jsonl")
    write_jsonl(val, out / "val.jsonl")
    write_jsonl(test, out / "test.jsonl")

    print(f"categories: {len(categories)}")
    print(f"total records: {len(records)}")
    print(f"train: {len(train)}  val: {len(val)}  test: {len(test)}")
    print(f"written to {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
