"""
scripts/train_bias_model.py
============================
Train and serialise the bias detection model.

Trains a TF-IDF + LogisticRegression pipeline on a curated
set of biased and neutral job description examples, then saves
the model to models/bias_detector_v1.pkl.

Run
---
python scripts/train_bias_model.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.bias_detector import BiasDetector

# ---------------------------------------------------------------------------
# Training data
# Label: 1 = biased job description, 0 = neutral job description
# ---------------------------------------------------------------------------

TRAINING_DATA: list[tuple[str, int]] = [
    # ── Biased examples (label=1) ──────────────────────────────────────
    (
        "We are looking for a young, energetic rockstar developer who is aggressive "
        "and competitive. The ideal candidate is a native English speaker who fits "
        "our culture perfectly. Must be able-bodied and able to stand for long hours.",
        1,
    ),
    (
        "Seeking an ambitious ninja programmer. Digital natives preferred. "
        "Must be a dominant personality with strong manpower and a warrior mentality.",
        1,
    ),
    (
        "We need a decisive, fearless leader who is superior to average candidates. "
        "You should be a chairman-level thinker. Youthful energy is a plus. "
        "Must be a native speaker; no disability accommodations.",
        1,
    ),
    (
        "Looking for a confident, assertive salesman. Must be willing to stand "
        "for long hours. We value cultural fit above all else. US citizen only.",
        1,
    ),
    (
        "We want a brilliant young mind fresh out of college. Digital native required. "
        "Competitive and aggressive work ethic. No remote work; must be local.",
        1,
    ),
    (
        "Seeking a stewardess-level communicator who is sympathetic and warm. "
        "Must demonstrate mankind's highest standards and normal behaviour.",
        1,
    ),
    (
        "You are a guru in your field—a true warrior who dominates the competition. "
        "We need someone with manpower and aggressive drive. Mentally strong only.",
        1,
    ),
    (
        "Only recent graduates with youthful enthusiasm need apply. Must be "
        "a native English speaker. We pride ourselves on cultural fit and loyalty.",
        1,
    ),
    (
        "Our team is looking for a chairman-calibre, independent, dominant individual. "
        "You must be a rockstar with unmatched ambition. No disability accommodations.",
        1,
    ),
    (
        "Join us as a fireman-style responder—aggressive under pressure, "
        "always dominant. Young professionals preferred. Native speaker mandatory.",
        1,
    ),
    # ── Neutral examples (label=0) ─────────────────────────────────────
    (
        "We are seeking a Senior Software Engineer with 5+ years of Python experience. "
        "You will design scalable APIs, mentor junior engineers, and collaborate with "
        "cross-functional teams. Remote-friendly. Equal opportunity employer.",
        0,
    ),
    (
        "Data Scientist role: build predictive models, analyse large datasets, and "
        "communicate insights to stakeholders. Strong Python and SQL skills required. "
        "We welcome candidates from all backgrounds.",
        0,
    ),
    (
        "Product Manager position: define product strategy, work closely with "
        "engineering and design, and deliver features on time. Excellent communication "
        "skills needed. Flexible hours. We value diversity and inclusion.",
        0,
    ),
    (
        "Machine Learning Engineer: design and deploy ML pipelines. "
        "Proficiency in PyTorch or TensorFlow. Experience with AWS or GCP. "
        "Open to candidates with non-traditional backgrounds.",
        0,
    ),
    (
        "DevOps Engineer: manage CI/CD pipelines, infrastructure as code, "
        "and cloud cost optimisation. Docker and Kubernetes experience preferred. "
        "We are an equal opportunity employer committed to workplace diversity.",
        0,
    ),
    (
        "Technical Lead: guide a team of 6 engineers on a fintech platform. "
        "Strong systems design and mentoring skills. Hybrid work available. "
        "We encourage applications from underrepresented groups.",
        0,
    ),
    (
        "Frontend Engineer: build accessible, high-performance React applications. "
        "TypeScript proficiency required. We support flexible working arrangements "
        "and are committed to an inclusive hiring process.",
        0,
    ),
    (
        "Data Engineer: design and maintain data pipelines using Spark and Airflow. "
        "PostgreSQL and dbt experience a plus. All qualified applicants will receive "
        "equal consideration regardless of protected characteristics.",
        0,
    ),
    (
        "Security Engineer: conduct threat modelling, pen testing, and incident "
        "response. CISSP or equivalent preferred. We are proud to be an inclusive "
        "employer that actively recruits diverse talent.",
        0,
    ),
    (
        "QA Engineer: own end-to-end test strategy for our SaaS platform. "
        "Selenium and pytest experience required. We offer visa sponsorship and "
        "reasonable accommodations for all applicants.",
        0,
    ),
    (
        "Solutions Architect: work with enterprise clients to design cloud solutions. "
        "Strong AWS skills required. We provide mentorship programs and support "
        "continuous learning for all team members.",
        0,
    ),
    (
        "Research Scientist – NLP: publish research and ship models to production. "
        "PhD preferred but not required. We actively encourage applications from "
        "candidates with diverse academic and professional journeys.",
        0,
    ),
]

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def main() -> None:
    texts  = [t for t, _ in TRAINING_DATA]
    labels = [l for _, l in TRAINING_DATA]

    print(f"Training on {len(texts)} examples ({sum(labels)} biased, {len(labels)-sum(labels)} neutral)…")

    # Cross-validation
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(ngram_range=(1, 3), max_features=20_000, sublinear_tf=True),
            ),
            (
                "clf",
                LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42),
            ),
        ]
    )

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    scores = cross_val_score(pipeline, texts, labels, cv=cv, scoring="f1")
    print(f"Cross-validation F1: {scores.mean():.3f} ± {scores.std():.3f}")

    # Final fit on all data
    pipeline.fit(texts, labels)
    preds = pipeline.predict(texts)
    print("\nClassification report (train set):")
    print(classification_report(labels, preds, target_names=["neutral", "biased"]))

    # Save
    save_path = Path("models/bias_detector_v1.pkl")
    BiasDetector.train_and_save(texts, labels, save_path=save_path)
    print(f"\n✓ Model saved to {save_path}")


if __name__ == "__main__":
    main()