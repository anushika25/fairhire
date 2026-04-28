"""
src/resume_parser.py
====================
Resume Parser – FairHire
Extracts structured, anonymised data from PDF resumes using
PyMuPDF (text extraction) and spaCy (NER for names / orgs).

Anonymisation removes:
  • Candidate name
  • Email address
  • Phone number
  • Gender pronouns / salutations
  • Nationality / age hints

Only the anonymised text is passed downstream to the scorer
so that protected attributes cannot influence the ranking.

Example
-------
>>> from src.resume_parser import ResumeParser
>>> parser = ResumeParser()
>>> result = parser.parse_file("data/raw/sample_resume.pdf")
>>> print(result.skills)
>>> print(result.experience_years)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF
import spacy
from loguru import logger

# ---------------------------------------------------------------------------
# Load spaCy model (small English; upgrade to en_core_web_trf for accuracy)
# ---------------------------------------------------------------------------
try:
    _NLP = spacy.load("en_core_web_sm")
except OSError:
    logger.warning(
        "spaCy model 'en_core_web_sm' not found. "
        "Run: python -m spacy download en_core_web_sm"
    )
    _NLP = None  # graceful degradation

# ---------------------------------------------------------------------------
# Regex patterns
# ---------------------------------------------------------------------------
_EMAIL_RE = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
_PHONE_RE = re.compile(
    r"(\+?1[\s\-.]?)?\(?\d{3}\)?[\s\-.]?\d{3}[\s\-.]?\d{4}"
)
_GENDER_RE = re.compile(
    r"\b(he|him|his|she|her|hers|they|them|mr\.?|mrs\.?|ms\.?|miss|sir|madam)\b",
    re.IGNORECASE,
)
_AGE_DOB_RE = re.compile(
    r"\b(date of birth|dob|d\.o\.b|age\s*:\s*\d{1,3}|born\s*:\s*\d{4})\b.{0,40}",
    re.IGNORECASE,
)
_NATIONALITY_RE = re.compile(
    r"\b(nationality|citizenship|ethnicity|ethnic origin|born in|native of)\b.{0,60}",
    re.IGNORECASE,
)
_EXP_YEARS_RE = re.compile(
    r"(\d+)\+?\s*years?\s*(?:of\s*)?(?:experience|exp\.?)?",
    re.IGNORECASE,
)
_DATE_RANGE_RE = re.compile(
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
    r"[\s,]+(\d{4})\s*[-–—to]+\s*"
    r"(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*[\s,]+)?"
    r"(\d{4}|present|current|now)",
    re.IGNORECASE,
)
_DEGREE_RE = re.compile(
    r"\b(b\.?s\.?c?|b\.?e\.?|b\.?tech|m\.?s\.?c?|m\.?e\.?|m\.?tech|"
    r"ph\.?d\.?|mba|bachelor|master|doctorate|associate|diploma)\b",
    re.IGNORECASE,
)
_TITLE_RE = re.compile(
    r"\b(software engineer|data scientist|product manager|devops engineer|"
    r"backend developer|frontend developer|full[- ]stack developer|"
    r"machine learning engineer|data analyst|qa engineer|"
    r"engineering manager|tech lead|principal engineer|staff engineer|"
    r"solutions architect|cloud architect|security engineer|"
    r"data engineer|mlops engineer|research scientist|"
    r"android developer|ios developer|mobile developer|"
    r"database administrator|systems administrator|network engineer)\b",
    re.IGNORECASE,
)

# Curated skill vocabulary (extend or replace with an external taxonomy)
_SKILLS_VOCAB: frozenset[str] = frozenset(
    {
        # Languages
        "python", "java", "javascript", "typescript", "c++", "c#",
        "go", "rust", "kotlin", "swift", "scala", "r", "matlab",
        # Databases
        "sql", "postgresql", "mysql", "sqlite", "mongodb", "redis",
        "cassandra", "elasticsearch", "dynamodb", "bigquery",
        # Cloud & DevOps
        "aws", "gcp", "azure", "docker", "kubernetes", "terraform",
        "ansible", "jenkins", "github actions", "circleci", "helm",
        # ML / AI
        "machine learning", "deep learning", "nlp", "computer vision",
        "tensorflow", "pytorch", "keras", "scikit-learn",
        "hugging face", "transformers", "xgboost", "lightgbm",
        # Web
        "fastapi", "django", "flask", "react", "vue", "angular",
        "next.js", "node.js", "graphql", "rest api",
        # Data
        "pandas", "numpy", "spark", "hadoop", "airflow", "dbt",
        "tableau", "power bi", "looker", "matplotlib",
        # Soft skills
        "leadership", "communication", "project management",
        "agile", "scrum", "kanban", "mentoring",
    }
)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class ParsedResume:
    """
    Structured, anonymised representation of a parsed resume.

    Attributes
    ----------
    raw_text         : Full text extracted from the PDF (contains PII).
    anonymized_text  : PII-stripped text safe for downstream ML.
    name             : Detected candidate name (kept server-side only).
    email            : Detected email (kept server-side only).
    phone            : Detected phone (kept server-side only).
    skills           : List of matched technical / soft skills.
    experience_years : Estimated total years of experience.
    job_titles       : Job titles found in the resume.
    education        : Education lines (degree mentions).
    certifications   : Certification mentions.
    source_file      : Original filename.
    parse_warnings   : Non-fatal issues encountered during parsing.
    """

    raw_text: str
    anonymized_text: str

    # PII – server-side only, never forwarded to scorer
    name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None

    # Professional attributes
    skills: list[str] = field(default_factory=list)
    experience_years: float = 0.0
    job_titles: list[str] = field(default_factory=list)
    education: list[str] = field(default_factory=list)
    certifications: list[str] = field(default_factory=list)

    source_file: Optional[str] = None
    parse_warnings: list[str] = field(default_factory=list)

    def to_safe_dict(self) -> dict:
        """Return a dict safe for API responses (no PII)."""
        return {
            "anonymized_text": self.anonymized_text,
            "skills": self.skills,
            "experience_years": self.experience_years,
            "job_titles": self.job_titles,
            "education": self.education,
            "certifications": self.certifications,
            "source_file": self.source_file,
            "parse_warnings": self.parse_warnings,
        }


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

class ResumeParser:
    """
    Parse PDF resumes into structured, anonymised ParsedResume objects.

    Parameters
    ----------
    use_spacy : bool
        Use spaCy NER for enhanced name/org detection. Defaults to True.
        Falls back gracefully if the model is not installed.

    Usage
    -----
    parser = ResumeParser()
    resume = parser.parse_file("resume.pdf")
    resume = parser.parse_bytes(pdf_bytes, source_name="applicant.pdf")
    """

    def __init__(self, use_spacy: bool = True) -> None:
        self.use_spacy = use_spacy and _NLP is not None
        if use_spacy and _NLP is None:
            logger.warning("[ResumeParser] spaCy unavailable; NER disabled.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse_file(self, path: str | Path) -> ParsedResume:
        """Parse a PDF file from disk."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Resume not found: {path}")
        return self.parse_bytes(path.read_bytes(), source_name=path.name)

    def parse_bytes(
        self,
        pdf_bytes: bytes,
        source_name: Optional[str] = None,
    ) -> ParsedResume:
        """Parse raw PDF bytes into a ParsedResume."""
        raw_text = self._extract_text(pdf_bytes)
        if not raw_text.strip():
            logger.warning(f"[ResumeParser] No text in '{source_name}'. Scanned PDF?")

        resume = ParsedResume(
            raw_text=raw_text,
            anonymized_text="",
            source_file=source_name,
        )

        self._extract_contact(resume)
        self._extract_skills(resume)
        self._extract_education(resume)
        self._extract_experience(resume)
        self._extract_job_titles(resume)
        self._extract_certifications(resume)
        resume.anonymized_text = self._anonymize(resume)

        logger.info(
            "[ResumeParser] '{}' → skills={}, exp={:.1f}y, degrees={}",
            source_name,
            len(resume.skills),
            resume.experience_years,
            len(resume.education),
        )
        return resume

    # ------------------------------------------------------------------
    # Text extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_text(pdf_bytes: bytes) -> str:
        """Extract plain text from PDF using PyMuPDF."""
        parts: list[str] = []
        try:
            with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
                for page in doc:
                    parts.append(page.get_text("text"))
        except Exception as exc:
            logger.error(f"[ResumeParser] PDF extraction error: {exc}")
        return "\n".join(parts)

    # ------------------------------------------------------------------
    # Field extractors
    # ------------------------------------------------------------------

    def _extract_contact(self, resume: ParsedResume) -> None:
        text = resume.raw_text

        # Email
        m = _EMAIL_RE.search(text)
        resume.email = m.group() if m else None

        # Phone
        m = _PHONE_RE.search(text)
        resume.phone = m.group().strip() if m else None

        # Name – prefer spaCy PERSON entity; fallback to first title-case line
        if self.use_spacy:
            doc = _NLP(text[:1000])  # first 1 000 chars usually has the name
            persons = [ent.text for ent in doc.ents if ent.label_ == "PERSON"]
            resume.name = persons[0] if persons else None

        if not resume.name:
            for line in text.splitlines():
                stripped = line.strip()
                if 2 <= len(stripped.split()) <= 4 and stripped.istitle():
                    resume.name = stripped
                    break

    def _extract_skills(self, resume: ParsedResume) -> None:
        lower = resume.raw_text.lower()
        resume.skills = sorted(
            skill for skill in _SKILLS_VOCAB if skill in lower
        )

    def _extract_education(self, resume: ParsedResume) -> None:
        seen: set[str] = set()
        for line in resume.raw_text.splitlines():
            if _DEGREE_RE.search(line):
                clean = line.strip()[:150]
                if clean and clean not in seen:
                    seen.add(clean)
                    resume.education.append(clean)

    def _extract_certifications(self, resume: ParsedResume) -> None:
        cert_re = re.compile(
            r"\b(aws certified|google certified|certified kubernetes|"
            r"pmp|cissp|ceh|comptia|azure certified|"
            r"tensorflow developer certificate|professional scrum)\b",
            re.IGNORECASE,
        )
        seen: set[str] = set()
        for line in resume.raw_text.splitlines():
            if cert_re.search(line):
                clean = line.strip()[:150]
                if clean and clean not in seen:
                    seen.add(clean)
                    resume.certifications.append(clean)

    def _extract_experience(self, resume: ParsedResume) -> None:
        text = resume.raw_text

        # Method 1: explicit "X years of experience"
        years_found: list[int] = [
            int(m.group(1)) for m in _EXP_YEARS_RE.finditer(text)
        ]
        if years_found:
            resume.experience_years = float(max(years_found))
            return

        # Method 2: sum date ranges
        total = 0.0
        for m in _DATE_RANGE_RE.finditer(text):
            start_year = int(m.group(1))
            end_raw = m.group(2).lower()
            end_year = 2024 if end_raw in ("present", "current", "now") else int(end_raw)
            total += max(0, end_year - start_year)
        resume.experience_years = min(total, 40.0)  # cap sanity

    def _extract_job_titles(self, resume: ParsedResume) -> None:
        seen: set[str] = set()
        for m in _TITLE_RE.finditer(resume.raw_text):
            title = m.group().strip().title()
            if title not in seen:
                seen.add(title)
                resume.job_titles.append(title)

    # ------------------------------------------------------------------
    # Anonymisation
    # ------------------------------------------------------------------

    def _anonymize(self, resume: ParsedResume) -> str:
        """
        Remove PII and bias-inducing attributes from raw text.

        Replacements
        ------------
        Name      → [NAME]
        Email     → [EMAIL]
        Phone     → [PHONE]
        Pronouns  → [PRONOUN]
        Age/DOB   → [AGE_REMOVED]
        Nationality → [NATIONALITY_REMOVED]
        """
        text = resume.raw_text

        if resume.name:
            text = text.replace(resume.name, "[NAME]")
        if resume.email:
            text = _EMAIL_RE.sub("[EMAIL]", text)
        if resume.phone:
            text = _PHONE_RE.sub("[PHONE]", text)

        text = _GENDER_RE.sub("[PRONOUN]", text)
        text = _AGE_DOB_RE.sub("[AGE_REMOVED] ", text)
        text = _NATIONALITY_RE.sub("[NATIONALITY_REMOVED] ", text)

        # Also use spaCy to strip remaining PERSON entities
        if self.use_spacy:
            doc = _NLP(text[:5000])
            for ent in reversed(doc.ents):
                if ent.label_ == "PERSON":
                    text = text[: ent.start_char] + "[NAME]" + text[ent.end_char :]

        return text.strip()


# ---------------------------------------------------------------------------
# CLI helper
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    import json

    if len(sys.argv) < 2:
        print("Usage: python resume_parser.py <path_to_resume.pdf>")
        sys.exit(1)

    parser = ResumeParser()
    result = parser.parse_file(sys.argv[1])
    print(json.dumps(result.to_safe_dict(), indent=2))