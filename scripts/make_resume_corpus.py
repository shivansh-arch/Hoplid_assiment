"""Generate the SYNTHETIC resume/JD corpus and graded relevance labels for Section C.

Ground truth comes from each resume's CANONICAL skill set (decided before any text is written), while the
resume TEXT uses varied surface forms (k8s, "built REST services", ...). Labels therefore never depend on
how well any retriever matches words: rubric -> 2 = has every must-have, 1 = has at least half, 0 = less.
Traps are planted on purpose: synonyms (BM25 misses), Java vs JavaScript, C vs C++, a negated skill
("no production Kafka experience" -> BM25 false positive), and a buzzword "hub" resume.

Run: python scripts/make_resume_corpus.py   (deterministic; outputs are committed)
"""
from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path

SURFACE = {
    "python": ["Python", "Python 3", "Python (pandas, NumPy)"],
    "kubernetes": ["Kubernetes", "k8s", "container orchestration on K8s"],
    "docker": ["Docker", "containerised services", "Dockerfiles and image builds"],
    "rest_api": ["REST APIs", "built REST services", "backend API development", "HTTP microservices"],
    "terraform": ["Terraform", "infrastructure as code with Terraform"],
    "aws": ["AWS", "Amazon Web Services", "EC2, S3 and Lambda"],
    "aws_cert": ["AWS Certified Solutions Architect"],
    "go": ["Go", "Golang"],
    "java": ["Java", "Spring Boot (Java)", "JVM services in Java"],
    "javascript": ["JavaScript", "JS and TypeScript", "ES6 JavaScript"],
    "react": ["React", "React front-ends", "React hooks"],
    "cpp": ["C++", "modern C++17", "C++ performance tuning"],
    "c": ["C", "embedded C", "C on microcontrollers"],
    "linux": ["Linux", "Linux kernel modules", "POSIX systems"],
    "kafka": ["Kafka", "Apache Kafka event streaming", "Kafka consumers and producers"],
    "sql": ["SQL", "PostgreSQL", "relational database design"],
    "ml": ["machine learning", "ML models", "predictive modelling"],
    "pytorch": ["PyTorch", "deep learning with PyTorch", "torch training loops"],
    "nlp": ["NLP", "natural language processing", "text classification"],
    "data_eng": ["data engineering", "ETL pipelines", "Airflow DAGs for batch data"],
    "spark": ["Spark", "PySpark", "distributed data processing on Spark"],
}

JDS = [
    ("JD01", "Backend Python Engineer", ["python", "rest_api", "docker"], ["kubernetes", "sql"]),
    ("JD02", "Platform / DevOps Engineer", ["kubernetes", "terraform", "aws"], ["aws_cert", "go"]),
    ("JD03", "Machine Learning Engineer", ["python", "ml", "pytorch"], ["nlp", "docker"]),
    ("JD04", "Data Engineer", ["data_eng", "spark", "sql"], ["kafka", "python"]),
    ("JD05", "Java Backend Engineer", ["java", "rest_api", "sql"], ["kafka"]),
    ("JD06", "Frontend Engineer", ["javascript", "react"], ["rest_api"]),
    ("JD07", "Embedded C++ Engineer", ["cpp", "linux"], ["c"]),
    ("JD08", "Streaming Platform Engineer", ["kafka", "java"], ["spark", "kubernetes"]),
]
DEV_JDS = {"JD01", "JD04", "JD07"}  # tune on these only; report on the other five

# Confusers: (JD id, canonical skills, misleading text line)
CONFUSERS = {
    "JD05": (["javascript", "react", "sql"], None),                    # JavaScript, not Java
    "JD04": (["sql"], "Experienced in data entry and spreadsheet data cleaning."),  # data entry != data eng
    "JD07": (["c", "linux"], None),                                     # C, not C++
    "JD08": (["java", "rest_api"], "No production Kafka experience yet; keen to learn Kafka."),  # negation
    "JD01": (["python", "ml"], None),
    "JD02": (["aws", "linux"], None),
    "JD03": (["python", "data_eng"], None),
    "JD06": (["java", "sql"], None),
}


def grade(skills: set[str], must: list[str]) -> int:
    have = len(set(must) & skills)
    if have == len(must):
        return 2
    return 1 if have >= math.ceil(len(must) / 2) else 0


def resume_text(rid: str, idx: int, skills: list[str], rng: random.Random, extra: str | None = None) -> str:
    forms = [rng.choice(SURFACE[s][1:] or SURFACE[s]) if rng.random() < 0.7 else SURFACE[s][0] for s in skills]
    years = rng.randint(1, 9)
    half = max(1, len(forms) // 2)
    lines = [
        f"# Resume {rid}",
        f"Name: Candidate {rid}",
        f"Email: {rid.lower()}@example.com | Phone: +1 555 010 {idx:04d}",
        "## Summary",
        f"Engineer with {years} years of experience. {extra or ''}".strip(),
        "## Skills",
        ", ".join(forms),
        "## Experience",
        f"### Engineer at Example Corp ({years} years)",
        f"- Worked with {', '.join(forms[:half]) or 'cross-functional teams'} on production systems.",
        f"- Delivered projects using {', '.join(forms[half:]) or 'modern best practices'}.",
        "## Education",
        "- B.Tech, Computer Science",
    ]
    return "\n".join(lines)


def main(out_dir: str = "data/synthetic", eval_dir: str = "eval", seed: int = 13) -> None:
    rng = random.Random(seed)
    resumes: list[dict] = []

    def add(skills: list[str], extra: str | None = None) -> None:
        rid = f"R{len(resumes) + 1:02d}"
        resumes.append({"resume_id": rid, "skills": sorted(set(skills)),
                        "text": resume_text(rid, len(resumes) + 1, skills, rng, extra)})

    for _jd, _title, must, nice in JDS:
        add(must + nice[:1])                          # strong, mostly synonyms
        add(must + rng.sample(list(SURFACE), 1))      # strong + noise skill
        add(must[: math.ceil(len(must) / 2)])         # partial
    for _jd_id, (skills, extra) in CONFUSERS.items():
        add(skills, extra)
    add([], "Passionate, results-driven team player excited about AI, ML, cloud, data, APIs, agile, "
            "DevOps, Kubernetes-era culture and full-stack innovation.")  # hub: buzzwords, no real skills
    while len(resumes) < 40:
        add(rng.sample(list(SURFACE), rng.randint(2, 4)))

    jds = []
    for jd_id, title, must, nice in JDS:
        text = (f"# {title}\n## Must have\n{', '.join(SURFACE[s][0] for s in must)}\n"
                f"## Nice to have\n{', '.join(SURFACE[s][0] for s in nice)}")
        jds.append({"jd_id": jd_id, "title": title, "must": must, "nice": nice, "text": text,
                    "split": "dev" if jd_id in DEV_JDS else "test"})

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    Path(eval_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(out_dir) / "resumes.jsonl", "w", encoding="utf-8") as f:
        for r in resumes:
            f.write(json.dumps(r) + "\n")
    with open(Path(out_dir) / "jds.jsonl", "w", encoding="utf-8") as f:
        for j in jds:
            f.write(json.dumps(j) + "\n")
    with open(Path(eval_dir) / "resume_qrels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["jd_id", "resume_id", "grade"])
        for j in jds:
            for r in resumes:
                w.writerow([j["jd_id"], r["resume_id"], grade(set(r["skills"]), j["must"])])
    print(f"{len(resumes)} resumes, {len(jds)} JDs, {len(resumes) * len(jds)} labelled pairs")


if __name__ == "__main__":
    main()
