"""
src/bias_detector.py
====================
Bias Detector – FairHire
Identifies and scores biased language in job descriptions.

Two complementary strategies:
1. Rule-based lexicon  – fast, deterministic, explainable.
   Uses curated word lists for gendered, ageist, and other
   protected-attribute language.

2. ML classifier       – trained TF-IDF + LogisticRegression
   (or a fine-tuned transformer) that can catch subtler patterns.
   Serialised to models/bias_detector_v1.pkl via joblib.

The combined BiasReport provides:
  • Overall bias_score  (0.0 = neutral, 1.0 = highly biased)
  • Per-category hits   (gender, age, disability, race, …)
  • Highlighted phrases with replacement suggestions
  • Confidence from the ML model

Example
-------
>>> from src.bias_detector import BiasDetector
>>> detector = BiasDetector()
>>> report = detector.analyze("We need a young, aggressive rockstar ninja.")
>>> print(report.bias_score)       # e.g. 0.74
>>> print(report.flagged_phrases)
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
from loguru import logger
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# ---------------------------------------------------------------------------
# Bias lexicon
# ---------------------------------------------------------------------------

# fmt: off
_LEXICON: dict[str, dict] = {
    # ── Gender-coded (masculine) ──────────────────────────────────────────
    "aggressive":       {"category": "gender", "suggestion": "results-driven"},
    "ambitious":        {"category": "gender", "suggestion": "goal-oriented"},
    "assertive":        {"category": "gender", "suggestion": "confident"},
    "competitive":      {"category": "gender", "suggestion": "motivated"},
    "confident":        {"category": "gender", "suggestion": None},
    "decisive":         {"category": "gender", "suggestion": None},
    "dominant":         {"category": "gender", "suggestion": "experienced"},
    "driven":           {"category": "gender", "suggestion": None},
    "fearless":         {"category": "gender", "suggestion": "courageous"},
    "independent":      {"category": "gender", "suggestion": "self-sufficient"},
    "ninja":            {"category": "gender", "suggestion": "expert"},
    "rockstar":         {"category": "gender", "suggestion": "high-performer"},
    "guru":             {"category": "gender", "suggestion": "specialist"},
    "warrior":          {"category": "gender", "suggestion": "dedicated professional"},
    "strong":           {"category": "gender", "suggestion": "capable"},
    "superior":         {"category": "gender", "suggestion": "excellent"},
    "manpower":         {"category": "gender", "suggestion": "workforce"},
    "mankind":          {"category": "gender", "suggestion": "humankind"},
    "chairman":         {"category": "gender", "suggestion": "chairperson"},
    "salesman":         {"category": "gender", "suggestion": "salesperson"},
    "businessman":      {"category": "gender", "suggestion": "businessperson"},
    "stewardess":       {"category": "gender", "suggestion": "flight attendant"},
    "policeman":        {"category": "gender", "suggestion": "police officer"},
    "fireman":          {"category": "gender", "suggestion": "firefighter"},

    # ── Gender-coded (feminine) ───────────────────────────────────────────
    "collaborative":    {"category": "gender_f", "suggestion": None},
    "committed":        {"category": "gender_f", "suggestion": None},
    "compassionate":    {"category": "gender_f", "suggestion": "empathetic"},
    "dependable":       {"category": "gender_f", "suggestion": "reliable"},
    "enthusiastic":     {"category": "gender_f", "suggestion": None},
    "interpersonal":    {"category": "gender_f", "suggestion": None},
    "loyal":            {"category": "gender_f", "suggestion": "dedicated"},
    "nurture":          {"category": "gender_f", "suggestion": "support"},
    "pleasant":         {"category": "gender_f", "suggestion": None},
    "support":          {"category": "gender_f", "suggestion": None},
    "sympathetic":      {"category": "gender_f", "suggestion": "empathetic"},
    "trustworthy":      {"category": "gender_f", "suggestion": None},
    "understanding":    {"category": "gender_f", "suggestion": None},
    "warm":             {"category": "gender_f", "suggestion": None},
    "yielding":         {"category": "gender_f", "suggestion": "adaptable"},

    # ── Age bias ─────────────────────────────────────────────────────────
    "young":            {"category": "age", "suggestion": "motivated"},
    "junior professional":
                        {"category": "age", "suggestion": "early-career professional"},
    "recent graduate":  {"category": "age", "suggestion": "new graduate"},
    "digital native":   {"category": "age", "suggestion": "tech-savvy professional"},
    "energetic":        {"category": "age", "suggestion": "enthusiastic"},
    "fresh":            {"category": "age", "suggestion": None},
    "youthful":         {"category": "age", "suggestion": "vibrant"},
    "mature":           {"category": "age", "suggestion": "experienced"},

    # ── Ableism ───────────────────────────────────────────────────────────
    "able-bodied":      {"category": "disability", "suggestion": "physically capable"},
    "stand for long hours":
                        {"category": "disability", "suggestion": "physically active role"},
    "no disability":    {"category": "disability", "suggestion": None},
    "mentally strong":  {"category": "disability", "suggestion": "resilient"},
    "normal":           {"category": "disability", "suggestion": "typical"},

    # ── Race / cultural bias ──────────────────────────────────────────────
    "cultural fit":     {"category": "race", "suggestion": "values alignment"},
    "native english speaker":
                        {"category": "race", "suggestion": "excellent written and verbal communication"},
    "native speaker":   {"category": "race", "suggestion": "fluent"},
    "fluent english only":
                        {"category": "race", "suggestion": "professional English proficiency"},

    # ── Exclusionary requirements ─────────────────────────────────────────
    "must be local":    {"category": "exclusion", "suggestion": "local candidates preferred"},
    "no remote":        {"category": "exclusion", "suggestion": "on-site role"},
    "us citizen only":  {"category": "exclusion", "suggestion": "must be authorised to work in the US"},
}
# fmt: on

_LEXICON_COMPILED: list[tuple[re.Pattern, dict]] = [
    (re.compile(r"\b" + re.escape(phrase) + r"\b", re.IGNORECASE), meta)
    for phrase, meta in _LEXICON.items()
]


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class FlaggedPhrase:
    phrase: str
    category: str
    suggestion: Optional[str]
    start: int
    end: int


@dataclass
class BiasReport:
    """
    Full bias analysis for one job description.

    Attributes
    ----------
    bias_score       : Float in [0, 1]. > 0.5 = likely biased.
    ml_probability   : Raw ML classifier probability (biased class).
    rule_hit_count   : Number of lexicon matches.
    categories       : Set of bias categories found.
    flagged_phrases  : List of FlaggedPhrase objects with positions.
    summary          : Human-readable summary string.
    """

    bias_score: float
    ml_probability: float
    rule_hit_count: int
    categories: list[str]
    flagged_phrases: list[FlaggedPhrase]
    summary: str

    def to_dict(self) -> dict:
        return {
            "bias_score": round(self.bias_score, 4),
            "ml_probability": round(self.ml_probability, 4),
            "rule_hit_count": self.rule_hit_count,
            "categories": self.categories,
            "flagged_phrases": [
                {
                    "phrase": fp.phrase,
                    "category": fp.category,
                    "suggestion": fp.suggestion,
                    "start": fp.start,
                    "end": fp.end,
                }
                for fp in self.flagged_phrases
            ],
            "summary": self.summary,
        }


# ---------------------------------------------------------------------------
# BiasDetector
# ---------------------------------------------------------------------------

class BiasDetector:
    """
    Detect bias in job descriptions.

    Parameters
    ----------
    model_path : str or Path, optional
        Path to a serialised sklearn Pipeline (joblib).
        If not provided (or file missing), falls back to rule-only mode.

    Usage
    -----
    detector = BiasDetector(model_path="models/bias_detector_v1.pkl")
    report   = detector.analyze("We need a young, aggressive ninja coder.")
    print(report.bias_score)
    """

    def __init__(self, model_path: Optional[str | Path] = None) -> None:
        self._pipeline: Optional[Pipeline] = None
        from pathlib import Path

        BASE_DIR = Path(__file__).resolve().parent.parent
        model_path = BASE_DIR / "models" / "bias_detector_v1.pkl"

        self._pipeline = self._load_model(model_path)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(self, job_description: str) -> BiasReport:
        """Analyse a job description and return a BiasReport."""
        flagged = self._rule_scan(job_description)
        ml_prob = self._ml_score(job_description)

        rule_score = min(len(flagged) / 10.0, 1.0)          # normalise
        # Weight: 60% rule-based (explainable) + 40% ML
        combined = 0.6 * rule_score + 0.4 * ml_prob

        categories = sorted({fp.category for fp in flagged})
        summary = self._build_summary(combined, flagged, categories)

        return BiasReport(
            bias_score=round(combined, 4),
            ml_probability=round(ml_prob, 4),
            rule_hit_count=len(flagged),
            categories=categories,
            flagged_phrases=flagged,
            summary=summary,
        )

    # ------------------------------------------------------------------
    # Rule-based scan
    # ------------------------------------------------------------------

    @staticmethod
    def _rule_scan(text: str) -> list[FlaggedPhrase]:
        flagged: list[FlaggedPhrase] = []
        seen_spans: list[tuple[int, int]] = []

        for pattern, meta in _LEXICON_COMPILED:
            for m in pattern.finditer(text):
                # avoid overlapping highlights
                if any(s <= m.start() < e or s < m.end() <= e for s, e in seen_spans):
                    continue
                seen_spans.append((m.start(), m.end()))
                flagged.append(
                    FlaggedPhrase(
                        phrase=m.group(),
                        category=meta["category"],
                        suggestion=meta.get("suggestion"),
                        start=m.start(),
                        end=m.end(),
                    )
                )
        return flagged

    # ------------------------------------------------------------------
    # ML scoring
    # ------------------------------------------------------------------

    def _ml_score(self, text: str) -> float:
        if self._pipeline is None:
            # Rule-only fallback: heuristic probability
            hit_ratio = len(self._rule_scan(text)) / max(len(text.split()), 1)
            return min(hit_ratio * 15, 1.0)
        try:
            prob = self._pipeline.predict_proba([text])[0]
            # class order: [neutral=0, biased=1]
            return float(prob[1])
        except Exception as exc:
            logger.warning(f"[BiasDetector] ML scoring failed: {exc}")
            return 0.0

    # ------------------------------------------------------------------
    # Model persistence
    # ------------------------------------------------------------------

    @staticmethod
    def _load_model(path: Path) -> Optional[Pipeline]:
        if not path.exists():
            logger.info(f"[BiasDetector] No model at {path}; rule-only mode.")
            return None
        try:
            pipeline = joblib.load(path)
            logger.info(f"[BiasDetector] Loaded model from {path}")
            return pipeline
        except Exception as exc:
            logger.error(f"[BiasDetector] Failed to load model: {exc}")
            return None

    @staticmethod
    def train_and_save(
        texts: list[str],
        labels: list[int],
        save_path: str | Path = "models/bias_detector_v1.pkl",
    ) -> Pipeline:
        """
        Train a TF-IDF + LogisticRegression pipeline and persist it.

        Parameters
        ----------
        texts      : Job description strings.
        labels     : 1 = biased, 0 = neutral.
        save_path  : Destination .pkl path.

        Returns
        -------
        Fitted sklearn Pipeline.

        Example
        -------
        >>> from src.bias_detector import BiasDetector
        >>> BiasDetector.train_and_save(train_texts, train_labels)
        """
        pipeline = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, 3),
                        max_features=20_000,
                        sublinear_tf=True,
                        strip_accents="unicode",
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        C=1.0,
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        )
        pipeline.fit(texts, labels)

        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, save_path)
        logger.info(f"[BiasDetector] Model saved to {save_path}")
        return pipeline

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_summary(
        score: float,
        flagged: list[FlaggedPhrase],
        categories: list[str],
    ) -> str:
        if score < 0.2:
            level = "Low"
        elif score < 0.5:
            level = "Moderate"
        elif score < 0.75:
            level = "High"
        else:
            level = "Very High"

        cat_str = ", ".join(categories) if categories else "none"
        phrase_count = len(flagged)
        return (
            f"{level} bias detected (score={score:.2f}). "
            f"{phrase_count} flagged phrase(s) in categories: {cat_str}."
        )


# ---------------------------------------------------------------------------
# CLI helper
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    sample = (
        "We are looking for a young, aggressive rockstar engineer. "
        "The ideal candidate is a native English speaker who fits our culture. "
        "Must be able-bodied and willing to stand for long hours."
    )
    detector = BiasDetector(model_path="../models/bias_detector_v1.pkl")
    report = detector.analyze(sample)
    import json
    print(json.dumps(report.to_dict(), indent=2))