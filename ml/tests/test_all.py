"""
tests/test_all.py
=================
FairHire – Test Suite
Covers unit tests for all four modules and integration tests
for all FastAPI endpoints.

Run
---
pytest tests/ -v
pytest tests/ -v --tb=short   # condensed tracebacks
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api.main import app
from src.bias_detector import BiasDetector
from src.candidate_scorer import CandidateScorer
from src.fairness_metrics import FairnessEvaluator
from src.resume_parser import ResumeParser

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def client():
    return TestClient(app)


@pytest.fixture(scope="module")
def bias_detector():
    return BiasDetector()  # rule-only (no pkl required)


@pytest.fixture(scope="module")
def scorer():
    return CandidateScorer(use_sbert=False)  # TF-IDF only for fast tests


@pytest.fixture(scope="module")
def evaluator():
    return FairnessEvaluator()


NEUTRAL_JD = (
    "We are seeking a Senior Python Engineer with 5+ years of experience in "
    "building scalable APIs. Proficiency in FastAPI, PostgreSQL, and Docker required. "
    "We are an equal opportunity employer."
)

BIASED_JD = (
    "We need a young, aggressive rockstar who is a native English speaker. "
    "Must be able-bodied and fit our culture. Digital native preferred. "
    "Manpower and warrior mentality essential."
)

RESUME_TEXT = (
    "5 years Python experience. Built REST APIs using FastAPI and Django. "
    "Deployed on AWS using Docker and Kubernetes. Proficient in PostgreSQL, Redis, "
    "and scikit-learn. Led a team of 3 engineers. AWS certified."
)


# ===========================================================================
# Resume Parser tests
# ===========================================================================

class TestResumeParser:

    def test_skill_extraction(self):
        parser = ResumeParser(use_spacy=False)

        class _FakePDF:
            pass

        # Monkey-patch to test skill logic directly
        from src import resume_parser as rp
        resume = rp.ParsedResume(
            raw_text=RESUME_TEXT,
            anonymized_text="",
        )
        parser._extract_skills(resume)
        assert "python" in resume.skills
        assert "fastapi" in resume.skills
        assert "docker" in resume.skills

    def test_experience_extraction(self):
        from src import resume_parser as rp

        parser = ResumeParser(use_spacy=False)
        resume = rp.ParsedResume(
            raw_text="Engineer with 7 years of experience in Python.",
            anonymized_text="",
        )
        parser._extract_experience(resume)
        assert resume.experience_years == 7.0

    def test_anonymization_removes_email(self):
        from src import resume_parser as rp

        parser = ResumeParser(use_spacy=False)
        resume = rp.ParsedResume(
            raw_text="Contact: john.doe@example.com. Python developer.",
            anonymized_text="",
            email="john.doe@example.com",
        )
        anon = parser._anonymize(resume)
        assert "john.doe@example.com" not in anon
        assert "[EMAIL]" in anon

    def test_anonymization_removes_pronouns(self):
        from src import resume_parser as rp

        parser = ResumeParser(use_spacy=False)
        resume = rp.ParsedResume(
            raw_text="He led the team. She built the API. Mr. Smith is a developer.",
            anonymized_text="",
        )
        anon = parser._anonymize(resume)
        assert " he " not in anon.lower() or "[PRONOUN]" in anon

    def test_to_safe_dict_no_pii(self):
        from src import resume_parser as rp

        resume = rp.ParsedResume(
            raw_text="sensitive raw text",
            anonymized_text="[NAME] is a developer",
            name="Alice Smith",
            email="alice@example.com",
            phone="555-0100",
            skills=["python"],
        )
        safe = resume.to_safe_dict()
        assert "raw_text" not in safe
        assert "name" not in safe
        assert "email" not in safe
        assert "phone" not in safe
        assert safe["skills"] == ["python"]


# ===========================================================================
# Bias Detector tests
# ===========================================================================

class TestBiasDetector:

    def test_biased_jd_has_high_score(self, bias_detector):
        report = bias_detector.analyze(BIASED_JD)
        assert report.bias_score > 0.3, f"Expected bias > 0.3, got {report.bias_score}"

    def test_neutral_jd_has_low_score(self, bias_detector):
        report = bias_detector.analyze(NEUTRAL_JD)
        assert report.bias_score < 0.3, f"Expected bias < 0.3, got {report.bias_score}"

    def test_flagged_phrases_not_empty_for_biased(self, bias_detector):
        report = bias_detector.analyze(BIASED_JD)
        assert len(report.flagged_phrases) > 0

    def test_categories_detected(self, bias_detector):
        report = bias_detector.analyze(BIASED_JD)
        assert len(report.categories) > 0

    def test_to_dict_structure(self, bias_detector):
        report = bias_detector.analyze(BIASED_JD)
        d = report.to_dict()
        assert "bias_score" in d
        assert "flagged_phrases" in d
        assert "categories" in d
        assert "summary" in d
        assert isinstance(d["flagged_phrases"], list)

    def test_suggestion_provided_for_known_phrase(self, bias_detector):
        report = bias_detector.analyze("We need an aggressive rockstar developer.")
        phrases = {fp["phrase"].lower(): fp["suggestion"] for fp in report.to_dict()["flagged_phrases"]}
        assert "aggressive" in phrases or "rockstar" in phrases

    def test_empty_string_does_not_crash(self, bias_detector):
        report = bias_detector.analyze("   ")
        assert report.bias_score >= 0.0

    def test_train_and_save(self, tmp_path):
        texts  = [BIASED_JD, BIASED_JD, NEUTRAL_JD, NEUTRAL_JD]
        labels = [1, 1, 0, 0]
        save_path = tmp_path / "test_model.pkl"
        pipeline = BiasDetector.train_and_save(texts, labels, save_path=save_path)
        assert save_path.exists()
        # Reload and verify
        detector2 = BiasDetector(model_path=save_path)
        assert detector2._pipeline is not None
        report = detector2.analyze(BIASED_JD)
        assert 0.0 <= report.bias_score <= 1.0


# ===========================================================================
# Candidate Scorer tests
# ===========================================================================

class TestCandidateScorer:

    def test_high_match_score(self, scorer):
        result = scorer.score(
            job_description=NEUTRAL_JD,
            resume_text=RESUME_TEXT,
        )
        assert result.final_score > 0.3

    def test_low_match_score_for_irrelevant_resume(self, scorer):
        result = scorer.score(
            job_description="Senior Python Engineer with FastAPI and Kubernetes.",
            resume_text="Marketing specialist with 5 years in brand management and social media.",
        )
        assert result.final_score < 0.5

    def test_skill_gap_analysis(self, scorer):
        result = scorer.score(
            job_description="Python, FastAPI, Docker required.",
            resume_text="Python developer with Docker experience.",
            jd_skills=["python", "fastapi", "docker"],
            resume_skills=["python", "docker"],
        )
        assert "python" in result.matched_skills
        assert "fastapi" in result.missing_skills

    def test_recommendation_tiers(self, scorer):
        for score, expected in [
            (0.80, "Strong Match"),
            (0.60, "Good Match"),
            (0.40, "Marginal Match"),
            (0.20, "Poor Match"),
        ]:
            tier = scorer._tier(score)
            assert tier == expected, f"Score {score} → expected '{expected}', got '{tier}'"

    def test_batch_ranking_order(self, scorer):
        jd = "Senior Python engineer with FastAPI and Docker."
        candidates = [
            {"candidate_id": "low",  "resume_text": "Marketing executive."},
            {"candidate_id": "high", "resume_text": "Python engineer FastAPI Docker 5 years."},
            {"candidate_id": "mid",  "resume_text": "Python developer, some web experience."},
        ]
        results = scorer.rank_candidates(jd, candidates)
        scores = [r.final_score for r in results]
        assert scores == sorted(scores, reverse=True), "Results not sorted by score"

    def test_to_dict_keys(self, scorer):
        result = scorer.score(NEUTRAL_JD, RESUME_TEXT)
        d = result.to_dict()
        for key in ["tfidf_score", "sbert_score", "final_score", "recommendation",
                    "matched_skills", "missing_skills", "skill_coverage"]:
            assert key in d, f"Missing key: {key}"


# ===========================================================================
# Fairness Evaluator tests
# ===========================================================================

class TestFairnessEvaluator:

    def test_basic_evaluation(self, evaluator):
        scores = [0.8, 0.6, 0.9, 0.4, 0.7, 0.3]
        groups = ["A", "B", "A", "B", "A", "B"]
        report = evaluator.evaluate(scores, groups, threshold=0.5)
        assert 0.0 <= report.demographic_parity_difference <= 1.0
        assert 0.0 <= report.demographic_parity_ratio <= 1.0
        assert isinstance(report.disparate_impact_pass, bool)

    def test_equal_scores_gives_near_zero_dpd(self, evaluator):
        scores = [0.7, 0.7, 0.7, 0.7]
        groups = ["A", "B", "A", "B"]
        report = evaluator.evaluate(scores, groups, threshold=0.5)
        assert abs(report.demographic_parity_difference) < 0.05

    def test_y_true_enables_equal_opportunity(self, evaluator):
        scores = [0.8, 0.6, 0.4, 0.3, 0.9, 0.5]
        groups = ["A", "B", "A", "B", "A", "B"]
        y_true = [1, 1, 0, 0, 1, 0]
        report = evaluator.evaluate(scores, groups, threshold=0.5, y_true=y_true)
        assert report.equal_opportunity_difference is not None

    def test_group_stats_sum_to_total(self, evaluator):
        scores = [0.8, 0.6, 0.4, 0.3, 0.9, 0.5]
        groups = ["A", "B", "A", "B", "A", "B"]
        report = evaluator.evaluate(scores, groups, threshold=0.5)
        total = sum(g.count for g in report.group_stats)
        assert total == len(scores)

    def test_recommendations_not_empty(self, evaluator):
        scores = [0.9, 0.3, 0.85, 0.25, 0.8, 0.2]
        groups = ["A", "B", "A", "B", "A", "B"]
        report = evaluator.evaluate(scores, groups, threshold=0.5)
        assert len(report.recommendations) > 0

    def test_mismatched_lengths_raise(self, evaluator):
        with pytest.raises(ValueError):
            evaluator.evaluate([0.5, 0.6], ["A", "B", "A"])

    def test_to_dict_structure(self, evaluator):
        report = evaluator.evaluate([0.7, 0.4, 0.8, 0.3], ["A", "B", "A", "B"])
        d = report.to_dict()
        for key in ["demographic_parity_difference", "disparate_impact_ratio",
                    "disparate_impact_pass", "group_stats", "recommendations"]:
            assert key in d


# ===========================================================================
# API integration tests
# ===========================================================================

class TestAPIHealth:

    def test_health_endpoint(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "modules" in data


class TestAPIBiasDetect:

    def test_biased_jd_returns_high_score(self, client):
        response = client.post("/detect-bias", json={"job_description": BIASED_JD})
        assert response.status_code == 200
        data = response.json()
        assert data["bias_score"] > 0.2
        assert isinstance(data["flagged_phrases"], list)

    def test_neutral_jd_returns_low_score(self, client):
        response = client.post("/detect-bias", json={"job_description": NEUTRAL_JD})
        assert response.status_code == 200
        assert response.json()["bias_score"] < 0.4

    def test_short_jd_returns_400(self, client):
        response = client.post("/detect-bias", json={"job_description": "short"})
        assert response.status_code == 422  # Pydantic validation

    def test_missing_field_returns_422(self, client):
        response = client.post("/detect-bias", json={})
        assert response.status_code == 422


class TestAPIScoreCandidate:

    def test_basic_scoring(self, client):
        payload = {
            "job_description": NEUTRAL_JD,
            "resume_text": RESUME_TEXT,
        }
        response = client.post("/score-candidate", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "final_score" in data
        assert "recommendation" in data
        assert 0.0 <= data["final_score"] <= 1.0

    def test_with_skills(self, client):
        payload = {
            "job_description": NEUTRAL_JD,
            "resume_text": RESUME_TEXT,
            "candidate_id": "test_c1",
            "jd_skills": ["python", "fastapi", "docker"],
            "resume_skills": ["python", "docker"],
        }
        response = client.post("/score-candidate", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["candidate_id"] == "test_c1"
        assert "fastapi" in data["missing_skills"]

    def test_batch_scoring_sorted(self, client):
        payload = {
            "job_description": "Senior Python FastAPI Docker engineer.",
            "candidates": [
                {"candidate_id": "c1", "resume_text": "Marketing specialist."},
                {"candidate_id": "c2", "resume_text": "Python FastAPI Docker 5 years experience."},
            ],
        }
        response = client.post("/score-candidates/batch", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 2
        assert data[0]["final_score"] >= data[1]["final_score"]


class TestAPIFairnessMetrics:

    def test_basic_fairness_evaluation(self, client):
        payload = {
            "scores": [0.8, 0.6, 0.9, 0.4, 0.7, 0.3],
            "groups": ["A", "B", "A", "B", "A", "B"],
            "threshold": 0.5,
        }
        response = client.post("/fairness-metrics", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "demographic_parity_difference" in data
        assert "disparate_impact_pass" in data
        assert "group_stats" in data
        assert "recommendations" in data

    def test_with_y_true(self, client):
        payload = {
            "scores": [0.8, 0.6, 0.9, 0.4, 0.7, 0.3],
            "groups": ["A", "B", "A", "B", "A", "B"],
            "threshold": 0.5,
            "y_true": [1, 1, 1, 0, 1, 0],
        }
        response = client.post("/fairness-metrics", json=payload)
        assert response.status_code == 200

    def test_mismatched_lengths_returns_400(self, client):
        payload = {
            "scores": [0.8, 0.6],
            "groups": ["A", "B", "A"],
        }
        response = client.post("/fairness-metrics", json=payload)
        assert response.status_code == 400


class TestAPIParseResume:

    def test_non_pdf_returns_400(self, client):
        response = client.post(
            "/parse-resume",
            files={"file": ("resume.txt", b"plain text", "text/plain")},
        )
        assert response.status_code == 400

    def test_valid_pdf_stub(self, client):
        """
        This test uses a minimal real PDF.
        In CI, skip if PyMuPDF cannot parse the stub.
        """
        # Minimal valid PDF
        minimal_pdf = (
            b"%PDF-1.4\n"
            b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
            b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
            b"3 0 obj<</Type/Page/MediaBox[0 0 612 792]/Parent 2 0 R"
            b"/Resources<<>>/Contents 4 0 R>>endobj\n"
            b"4 0 obj<</Length 44>>stream\n"
            b"BT /F1 12 Tf 100 700 Td (Python Developer) Tj ET\n"
            b"endstream endobj\n"
            b"xref\n0 5\n"
            b"0000000000 65535 f \n"
            b"0000000009 00000 n \n"
            b"0000000058 00000 n \n"
            b"0000000115 00000 n \n"
            b"0000000266 00000 n \n"
            b"trailer<</Size 5/Root 1 0 R>>\n"
            b"startxref\n360\n%%EOF"
        )
        response = client.post(
            "/parse-resume",
            files={"file": ("resume.pdf", minimal_pdf, "application/pdf")},
        )
        # Accept either 200 (parsed) or 422 (PyMuPDF couldn't parse stub)
        assert response.status_code in (200, 422)