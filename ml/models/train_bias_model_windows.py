"""
train_bias_model_windows.py
============================
FairHire – Bias Detection Model Trainer (Windows-Compatible)
============================================================
Trains a TF-IDF + Logistic Regression bias detection classifier
using ONLY packages available in a standard Python 3.10+ installation
plus scikit-learn and joblib (no loguru, no spaCy, no fairlearn needed).

Requirements (minimal)
-----------------------
    pip install scikit-learn joblib numpy

Usage
-----
    python train_bias_model_windows.py

Output
------
    models/bias_detector_v1.pkl   ← trained model ready for the API
"""

from __future__ import annotations

import logging
import pathlib
import sys

# ── Configure stdlib logging (replaces loguru) ────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("fairhire.train")

# ── Verify required packages ──────────────────────────────────────────────
REQUIRED = {"sklearn": "scikit-learn", "joblib": "joblib", "numpy": "numpy"}
missing = []
for mod, pkg in REQUIRED.items():
    try:
        __import__(mod)
    except ImportError:
        missing.append(pkg)

if missing:
    print("\n[ERROR] Missing required packages. Run:\n")
    print(f"    pip install {' '.join(missing)}\n")
    sys.exit(1)

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

# =============================================================================
# Training Data
# Label: 1 = biased job description  |  0 = neutral job description
# =============================================================================

TRAINING_DATA: list[tuple[str, int]] = [

    # ── Biased examples ───────────────────────────────────────────────────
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
        "Must be a native speaker; no disability accommodations available.",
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
        "Must demonstrate mankind's highest standards and exhibit normal behaviour.",
        1,
    ),
    (
        "You are a guru in your field — a true warrior who dominates the competition. "
        "We need someone with manpower and aggressive drive. Mentally strong only.",
        1,
    ),
    (
        "Only recent graduates with youthful enthusiasm need apply. Must be a native "
        "English speaker. We pride ourselves on cultural fit and employee loyalty.",
        1,
    ),
    (
        "Our team is looking for a chairman-calibre, independent, dominant individual. "
        "You must be a rockstar with unmatched ambition. No disability accommodations.",
        1,
    ),
    (
        "Join us as a fireman-style rapid responder — aggressive under pressure, "
        "always dominant. Young professionals preferred. Native speaker mandatory.",
        1,
    ),
    (
        "We need a strong, self-sufficient businessman who can handle the pressure. "
        "Must be mentally strong and physically able. Youthful team energy is vital. "
        "Only native English speakers will be considered for this role.",
        1,
    ),
    (
        "Looking for a policeman-level authority figure who is fearless and assertive. "
        "The ideal hire is a young go-getter with warrior-level commitment. "
        "Cultural fit and native English fluency are non-negotiable requirements.",
        1,
    ),
    (
        "We seek a driven, independent ninja coder — no hand-holding, no excuses. "
        "Must be able-bodied, competitive, and dominant in high-pressure environments. "
        "Digital native with youthful energy strongly preferred over experienced hires.",
        1,
    ),
    (
        "Hiring a loyal, warm, and sympathetic support specialist. Must be pleasant "
        "and understanding at all times. Normal background required. "
        "We value nurturing relationships with our customers above technical skills.",
        1,
    ),
    (
        "Aggressive sales guru wanted. Must be a dominant chairman-type with "
        "unstoppable manpower. Young blood preferred — fresh ideas, fresh energy. "
        "Stewardess-level charm combined with warrior-level persistence is ideal.",
        1,
    ),

    # ── Neutral examples ──────────────────────────────────────────────────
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
        "Machine Learning Engineer: design and deploy ML pipelines at scale. "
        "Proficiency in PyTorch or TensorFlow required. AWS or GCP experience a plus. "
        "Open to candidates with non-traditional backgrounds.",
        0,
    ),
    (
        "DevOps Engineer: manage CI/CD pipelines, infrastructure as code, and cloud "
        "cost optimisation. Docker and Kubernetes experience preferred. "
        "We are an equal opportunity employer committed to workplace diversity.",
        0,
    ),
    (
        "Technical Lead: guide a team of 6 engineers on a fintech platform. "
        "Strong systems design and mentoring skills required. Hybrid work available. "
        "We encourage applications from underrepresented groups in tech.",
        0,
    ),
    (
        "Frontend Engineer: build accessible, high-performance React applications. "
        "TypeScript proficiency required. We support flexible working arrangements "
        "and are committed to an inclusive hiring process for all applicants.",
        0,
    ),
    (
        "Data Engineer: design and maintain data pipelines using Spark and Airflow. "
        "PostgreSQL and dbt experience a plus. All qualified applicants will receive "
        "equal consideration regardless of any protected characteristics.",
        0,
    ),
    (
        "Security Engineer: conduct threat modelling, penetration testing, and incident "
        "response. CISSP or equivalent certification preferred. We are proud to be an "
        "inclusive employer that actively recruits diverse talent from all communities.",
        0,
    ),
    (
        "QA Engineer: own the end-to-end test strategy for our SaaS platform. "
        "Selenium and pytest experience required. We offer visa sponsorship and "
        "reasonable workplace accommodations for all applicants.",
        0,
    ),
    (
        "Solutions Architect: work with enterprise clients to design cloud solutions. "
        "Strong AWS skills required. We provide mentorship programs and actively "
        "support the continuous professional development of all team members.",
        0,
    ),
    (
        "Research Scientist – NLP: publish applied research and ship models to "
        "production. PhD preferred but not required. We actively encourage applications "
        "from candidates with diverse academic and professional backgrounds.",
        0,
    ),
    (
        "Engineering Manager: lead a distributed team of 8 engineers. Strong technical "
        "background in backend systems. Experience running agile ceremonies and "
        "growing people. We offer parental leave, flexible hours, and remote options.",
        0,
    ),
    (
        "Android Developer: build and maintain consumer-facing mobile applications. "
        "Kotlin proficiency required. Accessibility and performance are core values. "
        "We are a remote-first company welcoming applicants worldwide.",
        0,
    ),
    (
        "Database Administrator: manage and optimise PostgreSQL and MongoDB clusters. "
        "Experience with backup, recovery, and performance tuning required. "
        "Reasonable accommodations provided. EOE.",
        0,
    ),
    (
        "Cloud Architect: design multi-cloud infrastructure strategies for enterprise "
        "clients. Certifications in AWS, Azure, or GCP preferred. "
        "We support work-life balance with flexible scheduling and remote work.",
        0,
    ),
]

# =============================================================================
# Training Pipeline
# =============================================================================

def train(save_path: str = r"models\bias_detector_v1.pkl") -> Pipeline:
    """
    Train the TF-IDF + LogisticRegression bias detection pipeline.

    Parameters
    ----------
    save_path : str
        Windows-style path where the .pkl model will be saved.

    Returns
    -------
    Fitted sklearn Pipeline.
    """

    texts  = [text  for text, _     in TRAINING_DATA]
    labels = [label for _,    label in TRAINING_DATA]

    n_biased  = sum(labels)
    n_neutral = len(labels) - n_biased

    print()
    print("=" * 60)
    print("  FairHire – Bias Detection Model Trainer")
    print("=" * 60)
    print(f"  Total samples : {len(texts)}")
    print(f"  Biased  (1)   : {n_biased}")
    print(f"  Neutral (0)   : {n_neutral}")
    print()

    # ── Build pipeline ────────────────────────────────────────────────────
    pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 3),       # unigrams, bigrams, trigrams
                    max_features=20_000,
                    sublinear_tf=True,        # log(1+tf) scaling
                    strip_accents="unicode",
                    analyzer="word",
                    token_pattern=r"(?u)\b\w+\b",
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=1.0,
                    max_iter=1000,
                    class_weight="balanced",  # handle class imbalance
                    solver="lbfgs",
                    random_state=42,
                ),
            ),
        ]
    )

    # ── Cross-validation ──────────────────────────────────────────────────
    log.info("Running 3-fold stratified cross-validation ...")
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    for metric in ("accuracy", "f1", "precision", "recall"):
        scores = cross_val_score(pipeline, texts, labels, cv=cv, scoring=metric)
        log.info(
            "  %-12s: %.3f  ±  %.3f",
            metric.capitalize(),
            scores.mean(),
            scores.std(),
        )

    print()

    # ── Final fit on all data ─────────────────────────────────────────────
    log.info("Fitting final model on full training set ...")
    pipeline.fit(texts, labels)

    preds = pipeline.predict(texts)
    probs = pipeline.predict_proba(texts)[:, 1]

    print()
    print("Classification Report (training set)")
    print("-" * 42)
    print(
        classification_report(
            labels, preds,
            target_names=["neutral (0)", "biased (1)"],
        )
    )

    print("Confusion Matrix")
    print("-" * 20)
    cm = confusion_matrix(labels, preds)
    print(f"  TN={cm[0,0]}  FP={cm[0,1]}")
    print(f"  FN={cm[1,0]}  TP={cm[1,1]}")
    print()

    # ── Top biased / neutral indicator words ─────────────────────────────
    try:
        feature_names = pipeline.named_steps["tfidf"].get_feature_names_out()
        coefs = pipeline.named_steps["clf"].coef_[0]
        top_n = 10

        top_biased  = np.argsort(coefs)[-top_n:][::-1]
        top_neutral = np.argsort(coefs)[:top_n]

        print(f"Top {top_n} biased indicators :")
        for i in top_biased:
            print(f"    {feature_names[i]:<30s}  coef={coefs[i]:+.3f}")

        print()
        print(f"Top {top_n} neutral indicators :")
        for i in top_neutral:
            print(f"    {feature_names[i]:<30s}  coef={coefs[i]:+.3f}")
        print()
    except Exception:
        pass  # non-critical; skip if feature inspection fails

    # ── Save model ────────────────────────────────────────────────────────
    out_path = pathlib.Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, out_path)

    size_kb = out_path.stat().st_size / 1024
    log.info("Model saved  →  %s  (%.1f KB)", out_path.resolve(), size_kb)

    # ── Quick smoke-test on two examples ─────────────────────────────────
    print()
    print("Smoke test on two held-out examples:")
    print("-" * 50)
    smoke = [
        ("We need a young aggressive rockstar who is a native English speaker.", 1),
        ("We are an equal-opportunity employer seeking a skilled Python engineer.", 0),
    ]
    for text, true_label in smoke:
        pred  = pipeline.predict([text])[0]
        prob  = pipeline.predict_proba([text])[0][1]
        match = "✓" if pred == true_label else "✗"
        print(f"  {match}  pred={pred}  prob_biased={prob:.3f}  |  {text[:65]}...")

    print()
    print("=" * 60)
    print("  Training complete.")
    print(f"  Model → {out_path.resolve()}")
    print("=" * 60)
    print()

    return pipeline


# =============================================================================
# Verify saved model (optional but reassuring)
# =============================================================================

def verify(model_path: str = r"models\bias_detector_v1.pkl") -> None:
    """Load the saved model and run a quick verification."""
    path = pathlib.Path(model_path)
    if not path.exists():
        log.error("Model file not found: %s", path)
        return

    model: Pipeline = joblib.load(path)
    log.info("Verification – model loaded from %s", path)

    test_cases = [
        ("young aggressive rockstar native English speaker cultural fit", 1),
        ("equal opportunity employer skilled engineer remote flexible", 0),
        ("warrior mentality dominant ninja able-bodied manpower", 1),
        ("inclusive workplace diverse backgrounds mentoring flexible hours", 0),
    ]

    all_pass = True
    for text, expected in test_cases:
        pred = int(model.predict([text])[0])
        prob = model.predict_proba([text])[0][1]
        ok   = pred == expected
        if not ok:
            all_pass = False
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}]  expected={expected}  pred={pred}  "
              f"prob={prob:.3f}  |  {text[:55]}...")

    print()
    if all_pass:
        log.info("All verification tests passed.")
    else:
        log.warning("Some verification tests failed — consider expanding training data.")


# =============================================================================
# Entry point
# =============================================================================

if __name__ == "__main__":
    MODEL_PATH = r"models\bias_detector_v1.pkl"

    # Train
    train(save_path=MODEL_PATH)

    # Verify
    print("Running post-save verification ...")
    print("-" * 50)
    verify(model_path=MODEL_PATH)