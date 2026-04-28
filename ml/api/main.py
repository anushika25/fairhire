"""
api/main.py
===========
FairHire – FastAPI Backend
Exposes five REST endpoints:

  POST /parse-resume       – Upload PDF, receive structured + anonymised data.
  POST /detect-bias        – Analyse job description text for bias.
  POST /score-candidate    – Match anonymised resume to job description.
  POST /fairness-metrics   – Evaluate fairness across a candidate cohort.
  GET  /health             – Service health check.

Run locally
-----------
uvicorn api.main:app --reload --port 8000

Interactive docs
----------------
http://localhost:8000/docs   (Swagger UI)
http://localhost:8000/redoc  (ReDoc)
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from pydantic import BaseModel, Field

import joblib

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
model_path = os.path.join(BASE_DIR, "models", "bias_detector_v1.pkl")

model = joblib.load(model_path)

# Ensure src/ is on the path when running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.bias_detector import BiasDetector
from src.candidate_scorer import CandidateScorer
from src.fairness_metrics import FairnessEvaluator
from src.resume_parser import ResumeParser

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="FairHire API",
    description=(
        "AI-powered recruitment system focused on bias detection "
        "and fair candidate evaluation."
    ),
    version="1.0.0",
    contact={"name": "FairHire", "url": "https://github.com/yourorg/fairhire"},
    license_info={"name": "MIT"},
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Module singletons (loaded once at startup)
# ---------------------------------------------------------------------------

_MODEL_PATH = Path("models/bias_detector_v1.pkl")

_parser   = ResumeParser()
_detector = BiasDetector(model_path=_MODEL_PATH if _MODEL_PATH.exists() else None)
_scorer   = CandidateScorer()
_evaluator = FairnessEvaluator()


# ---------------------------------------------------------------------------
# Pydantic request / response schemas
# ---------------------------------------------------------------------------

# ── /detect-bias ────────────────────────────────────────────────────────────

class BiasDetectRequest(BaseModel):
    job_description: str = Field(
        ...,
        min_length=20,
        description="Full job description text to analyse for bias.",
        example=(
            "We need a young, aggressive rockstar engineer who is a native "
            "English speaker and fits our fast-paced culture."
        ),
    )


class BiasDetectResponse(BaseModel):
    bias_score: float
    ml_probability: float
    rule_hit_count: int
    categories: list[str]
    flagged_phrases: list[dict]
    summary: str


# ── /score-candidate ─────────────────────────────────────────────────────────

class ScoreCandidateRequest(BaseModel):
    job_description: str = Field(..., min_length=20, description="Job description text.")
    resume_text: str = Field(
        ...,
        min_length=20,
        description="Anonymised resume text (output of /parse-resume).",
    )
    candidate_id: Optional[str] = Field(None, description="Optional candidate identifier.")
    jd_skills: Optional[list[str]] = Field(None, description="Pre-extracted JD skills.")
    resume_skills: Optional[list[str]] = Field(None, description="Pre-extracted resume skills.")


class ScoreCandidateResponse(BaseModel):
    candidate_id: Optional[str]
    tfidf_score: float
    sbert_score: float
    final_score: float
    matched_skills: list[str]
    missing_skills: list[str]
    skill_coverage: float
    recommendation: str


# ── /score-candidates/batch ───────────────────────────────────────────────────

class CandidateEntry(BaseModel):
    resume_text: str
    candidate_id: Optional[str] = None
    skills: Optional[list[str]] = None


class BatchScoreRequest(BaseModel):
    job_description: str = Field(..., min_length=20)
    candidates: list[CandidateEntry] = Field(..., min_length=1)


# ── /fairness-metrics ────────────────────────────────────────────────────────

class FairnessRequest(BaseModel):
    scores: list[float] = Field(
        ...,
        description="Continuous match scores [0,1] per candidate.",
        example=[0.8, 0.6, 0.9, 0.4, 0.7, 0.3],
    )
    groups: list[str] = Field(
        ...,
        description="Sensitive attribute labels (e.g. 'M'/'F') per candidate.",
        example=["A", "B", "A", "B", "A", "B"],
    )
    threshold: float = Field(
        0.5,
        ge=0.0,
        le=1.0,
        description="Decision threshold to binarise scores.",
    )
    y_true: Optional[list[int]] = Field(
        None,
        description="Ground-truth hire labels (1=hired, 0=not). Enables Equal Opportunity.",
    )
    candidate_ids: Optional[list[str]] = None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", tags=["Utility"])
async def health():
    """
    Service health check.

    Returns status, version, and loaded-module summary.
    """
    return {
        "status": "ok",
        "version": app.version,
        "timestamp": time.time(),
        "modules": {
            "resume_parser": "loaded",
            "bias_detector": "loaded (model)" if _detector._pipeline else "loaded (rule-only)",
            "candidate_scorer": "loaded",
            "fairness_evaluator": "loaded",
        },
    }


@app.post(
    "/parse-resume",
    tags=["Resume"],
    summary="Parse a PDF resume",
    response_model=dict,
)
async def parse_resume(file: UploadFile = File(..., description="PDF resume file.")):
    """
    Upload a PDF resume and receive:
    - Anonymised text (PII removed)
    - Extracted skills, experience years, job titles, education
    - Parse warnings

    The raw text and PII (name, email, phone) are **never** returned.
    """
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files are accepted.",
        )

    pdf_bytes = await file.read()
    if len(pdf_bytes) > 10 * 1024 * 1024:  # 10 MB guard
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Resume must be smaller than 10 MB.",
        )

    try:
        resume = _parser.parse_bytes(pdf_bytes, source_name=file.filename)
        return {"status": "success", **resume.to_safe_dict()}
    except Exception as exc:
        logger.exception(f"[/parse-resume] Error: {exc}")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Failed to parse resume: {exc}",
        )


@app.post(
    "/detect-bias",
    tags=["Bias"],
    summary="Detect bias in a job description",
    response_model=BiasDetectResponse,
)
async def detect_bias(body: BiasDetectRequest):
    """
    Analyse a job description for biased language.

    Returns:
    - **bias_score**      – Combined score 0 (neutral) to 1 (highly biased)
    - **ml_probability**  – ML classifier probability
    - **flagged_phrases** – Each flagged phrase with its category and a suggested replacement
    - **categories**      – Types of bias found (gender, age, disability, race, …)
    - **summary**         – Human-readable summary
    """
    try:
        report = _detector.analyze(body.job_description)
        return BiasDetectResponse(**report.to_dict())
    except Exception as exc:
        logger.exception(f"[/detect-bias] Error: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


@app.post(
    "/score-candidate",
    tags=["Scoring"],
    summary="Score a single candidate against a job description",
    response_model=ScoreCandidateResponse,
)
async def score_candidate(body: ScoreCandidateRequest):
    """
    Match an anonymised resume to a job description.

    Returns:
    - **final_score**     – Weighted TF-IDF + Sentence-BERT similarity [0, 1]
    - **matched_skills**  – Skills present in both JD and resume
    - **missing_skills**  – Skills in JD not found in resume
    - **recommendation**  – Tier label (Strong / Good / Marginal / Poor Match)
    """
    try:
        result = _scorer.score(
            job_description=body.job_description,
            resume_text=body.resume_text,
            candidate_id=body.candidate_id,
            jd_skills=body.jd_skills,
            resume_skills=body.resume_skills,
        )
        return ScoreCandidateResponse(**result.to_dict())
    except Exception as exc:
        logger.exception(f"[/score-candidate] Error: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


@app.post(
    "/score-candidates/batch",
    tags=["Scoring"],
    summary="Score and rank multiple candidates",
    response_model=list[ScoreCandidateResponse],
)
async def score_candidates_batch(body: BatchScoreRequest):
    """
    Score and rank a list of candidates against a job description.

    Returns candidates sorted by **final_score** descending.
    """
    try:
        candidates = [c.model_dump() for c in body.candidates]
        results = _scorer.rank_candidates(body.job_description, candidates)
        return [ScoreCandidateResponse(**r.to_dict()) for r in results]
    except Exception as exc:
        logger.exception(f"[/score-candidates/batch] Error: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


@app.post(
    "/fairness-metrics",
    tags=["Fairness"],
    summary="Evaluate demographic fairness of candidate scores",
    response_model=dict,
)
async def fairness_metrics(body: FairnessRequest):
    """
    Evaluate fairness across demographic groups.

    Metrics returned:
    - **demographic_parity_difference** – Selection-rate gap (ideal: 0)
    - **demographic_parity_ratio**      – Selection-rate ratio (ideal: 1)
    - **equal_opportunity_difference**  – TPR gap (when y_true provided; ideal: 0)
    - **disparate_impact_ratio**        – EEOC 4/5ths metric (pass if >= 0.80)
    - **group_stats**                   – Per-group breakdown
    - **recommendations**               – Actionable fairness improvements
    """
    if len(body.scores) != len(body.groups):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="scores and groups must have the same length.",
        )
    if body.y_true and len(body.y_true) != len(body.scores):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="y_true must have the same length as scores.",
        )

    try:
        report = _evaluator.evaluate(
            scores=body.scores,
            groups=body.groups,
            threshold=body.threshold,
            y_true=body.y_true,
            candidate_ids=body.candidate_ids,
        )
        return {"status": "success", **report.to_dict()}
    except Exception as exc:
        logger.exception(f"[/fairness-metrics] Error: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))
