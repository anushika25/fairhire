"""
src/candidate_scorer.py
=======================
Candidate Scorer – FairHire
Ranks candidates against a job description using two complementary
similarity signals:

1. TF-IDF cosine similarity  – fast, keyword-overlap based.
2. Sentence-BERT             – semantic similarity using the
   'all-MiniLM-L6-v2' model (384-dim sentence embeddings).

The final score is a weighted combination (configurable).
Only anonymised resume text is used so that protected attributes
cannot influence the ranking.

Example
-------
>>> from src.candidate_scorer import CandidateScorer
>>> scorer = CandidateScorer()
>>> result = scorer.score(
...     job_description="Senior Python engineer with ML experience...",
...     resume_text="5 years Python, TensorFlow, scikit-learn...",
... )
>>> print(result.final_score)   # e.g. 0.78
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from loguru import logger
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Lazy import to avoid mandatory GPU dependency at import time
_sbert_model = None


def _get_sbert():
    global _sbert_model
    if _sbert_model is None:
        try:
            from sentence_transformers import SentenceTransformer
            _sbert_model = SentenceTransformer("all-MiniLM-L6-v2")
            logger.info("[CandidateScorer] Sentence-BERT model loaded.")
        except Exception as exc:
            logger.warning(f"[CandidateScorer] Sentence-BERT unavailable: {exc}")
    return _sbert_model


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class ScoringResult:
    """
    Scoring result for one candidate against one job description.

    Attributes
    ----------
    candidate_id    : Optional identifier for the candidate.
    tfidf_score     : TF-IDF cosine similarity [0, 1].
    sbert_score     : Sentence-BERT cosine similarity [0, 1].
    final_score     : Weighted combination [0, 1].
    matched_skills  : Skills present in both JD and resume.
    missing_skills  : Skills in JD but not in resume.
    skill_coverage  : Fraction of JD skills covered.
    recommendation  : Human-readable tier (Strong / Good / Marginal / Poor).
    """

    candidate_id: Optional[str]
    tfidf_score: float
    sbert_score: float
    final_score: float
    matched_skills: list[str]
    missing_skills: list[str]
    skill_coverage: float
    recommendation: str

    def to_dict(self) -> dict:
        return {
            "candidate_id": self.candidate_id,
            "tfidf_score": round(self.tfidf_score, 4),
            "sbert_score": round(self.sbert_score, 4),
            "final_score": round(self.final_score, 4),
            "matched_skills": self.matched_skills,
            "missing_skills": self.missing_skills,
            "skill_coverage": round(self.skill_coverage, 4),
            "recommendation": self.recommendation,
        }


# ---------------------------------------------------------------------------
# Scorer
# ---------------------------------------------------------------------------

class CandidateScorer:
    """
    Score a candidate's (anonymised) resume against a job description.

    Parameters
    ----------
    tfidf_weight : float
        Weight for TF-IDF signal. Default 0.4.
    sbert_weight : float
        Weight for Sentence-BERT signal. Default 0.6.
        tfidf_weight + sbert_weight should equal 1.0.
    use_sbert    : bool
        Enable Sentence-BERT. Disable for CPU-only / low-latency use.

    Usage
    -----
    scorer = CandidateScorer()
    result = scorer.score(job_description, resume_text, candidate_id="c001")

    # Batch scoring (ranked)
    results = scorer.rank_candidates(job_description, resume_list)
    """

    def __init__(
        self,
        tfidf_weight: float = 0.4,
        sbert_weight: float = 0.6,
        use_sbert: bool = True,
    ) -> None:
        if abs(tfidf_weight + sbert_weight - 1.0) > 1e-6:
            raise ValueError("tfidf_weight + sbert_weight must equal 1.0")
        self.tfidf_weight = tfidf_weight
        self.sbert_weight = sbert_weight
        self.use_sbert = use_sbert

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def score(
        self,
        job_description: str,
        resume_text: str,
        candidate_id: Optional[str] = None,
        jd_skills: Optional[list[str]] = None,
        resume_skills: Optional[list[str]] = None,
    ) -> ScoringResult:
        """
        Score one candidate against a job description.

        Parameters
        ----------
        job_description : Full job description text.
        resume_text     : Anonymised resume text.
        candidate_id    : Optional identifier.
        jd_skills       : Pre-extracted JD skills (optional).
        resume_skills   : Pre-extracted resume skills (optional).
        """
        tfidf_score = self._tfidf_similarity(job_description, resume_text)
        sbert_score = self._sbert_similarity(job_description, resume_text)

        if not self.use_sbert or _get_sbert() is None:
            final = tfidf_score
        else:
            final = self.tfidf_weight * tfidf_score + self.sbert_weight * sbert_score

        # Skill gap analysis
        matched, missing, coverage = self._skill_gap(jd_skills, resume_skills)

        # Blend skill coverage into final score (10% weight)
        final = 0.9 * final + 0.1 * coverage

        recommendation = self._tier(final)

        logger.debug(
            "[CandidateScorer] id={} tfidf={:.3f} sbert={:.3f} final={:.3f}",
            candidate_id,
            tfidf_score,
            sbert_score,
            final,
        )

        return ScoringResult(
            candidate_id=candidate_id,
            tfidf_score=round(tfidf_score, 4),
            sbert_score=round(sbert_score, 4),
            final_score=round(final, 4),
            matched_skills=matched,
            missing_skills=missing,
            skill_coverage=round(coverage, 4),
            recommendation=recommendation,
        )

    def rank_candidates(
        self,
        job_description: str,
        candidates: list[dict],
    ) -> list[ScoringResult]:
        """
        Score and rank a list of candidates.

        Parameters
        ----------
        job_description : Job description text.
        candidates      : List of dicts with keys:
                          'resume_text' (str, required),
                          'candidate_id' (str, optional),
                          'skills' (list[str], optional).

        Returns
        -------
        List of ScoringResult sorted by final_score descending.

        Example
        -------
        >>> results = scorer.rank_candidates(jd, [
        ...     {"candidate_id": "c1", "resume_text": "..."},
        ...     {"candidate_id": "c2", "resume_text": "..."},
        ... ])
        """
        results = [
            self.score(
                job_description=job_description,
                resume_text=c["resume_text"],
                candidate_id=c.get("candidate_id"),
                resume_skills=c.get("skills"),
            )
            for c in candidates
        ]
        return sorted(results, key=lambda r: r.final_score, reverse=True)

    # ------------------------------------------------------------------
    # Similarity methods
    # ------------------------------------------------------------------

    @staticmethod
    def _tfidf_similarity(text_a: str, text_b: str) -> float:
        """Compute TF-IDF cosine similarity between two texts."""
        try:
            vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                stop_words="english",
                sublinear_tf=True,
            )
            tfidf = vectorizer.fit_transform([text_a, text_b])
            sim = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
            return float(np.clip(sim, 0.0, 1.0))
        except Exception as exc:
            logger.warning(f"[CandidateScorer] TF-IDF failed: {exc}")
            return 0.0

    @staticmethod
    def _sbert_similarity(text_a: str, text_b: str) -> float:
        """Compute Sentence-BERT cosine similarity."""
        model = _get_sbert()
        if model is None:
            return 0.0
        try:
            embeddings = model.encode([text_a, text_b], convert_to_numpy=True)
            # Cosine similarity
            a, b = embeddings[0], embeddings[1]
            sim = float(
                np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)
            )
            return float(np.clip(sim, 0.0, 1.0))
        except Exception as exc:
            logger.warning(f"[CandidateScorer] SBERT failed: {exc}")
            return 0.0

    # ------------------------------------------------------------------
    # Skill gap
    # ------------------------------------------------------------------

    @staticmethod
    def _skill_gap(
        jd_skills: Optional[list[str]],
        resume_skills: Optional[list[str]],
    ) -> tuple[list[str], list[str], float]:
        if not jd_skills:
            return [], [], 0.5  # neutral when JD skills unknown
        jd_set = {s.lower() for s in jd_skills}
        res_set = {s.lower() for s in (resume_skills or [])}
        matched = sorted(jd_set & res_set)
        missing = sorted(jd_set - res_set)
        coverage = len(matched) / len(jd_set) if jd_set else 0.5
        return matched, missing, coverage

    # ------------------------------------------------------------------
    # Recommendation tier
    # ------------------------------------------------------------------

    @staticmethod
    def _tier(score: float) -> str:
        if score >= 0.75:
            return "Strong Match"
        elif score >= 0.55:
            return "Good Match"
        elif score >= 0.35:
            return "Marginal Match"
        else:
            return "Poor Match"


# ---------------------------------------------------------------------------
# CLI helper
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import json

    jd = """
    We are looking for a Senior Python Engineer with strong experience in
    machine learning, FastAPI, and cloud infrastructure (AWS or GCP).
    The candidate should be proficient in scikit-learn, pandas, and Docker.
    """

    resume = """
    5 years of Python development. Led ML projects using scikit-learn and
    TensorFlow. Deployed REST APIs with FastAPI on AWS. Proficient in Docker
    and Kubernetes. Strong experience with pandas and numpy.
    """

    scorer = CandidateScorer(use_sbert=False)  # TF-IDF only for quick demo
    result = scorer.score(
        job_description=jd,
        resume_text=resume,
        candidate_id="demo_001",
        jd_skills=["python", "machine learning", "fastapi", "aws", "docker", "scikit-learn", "pandas"],
        resume_skills=["python", "machine learning", "fastapi", "aws", "docker", "scikit-learn", "pandas", "tensorflow", "kubernetes"],
    )
    print(json.dumps(result.to_dict(), indent=2))