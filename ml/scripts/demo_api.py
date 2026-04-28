"""
scripts/demo_api.py
===================
End-to-end demo: calls every FairHire API endpoint and prints
results. Requires the API to be running at http://localhost:8000.

Run
---
# Terminal 1 – start the API
uvicorn api.main:app --reload --port 8000

# Terminal 2 – run this demo
python scripts/demo_api.py
"""

from __future__ import annotations

import json
import sys
import httpx

BASE = "http://localhost:8000"


def section(title: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


def pp(data: dict | list) -> None:
    print(json.dumps(data, indent=2))


def main() -> None:
    client = httpx.Client(timeout=30)

    # ── Health check ──────────────────────────────────────────────────────
    section("GET /health")
    resp = client.get(f"{BASE}/health")
    resp.raise_for_status()
    pp(resp.json())

    # ── Bias detection ────────────────────────────────────────────────────
    section("POST /detect-bias  (biased JD)")
    biased_jd = (
        "We need a young, aggressive rockstar engineer who is a native English "
        "speaker. Must be able-bodied with a warrior mentality. Digital native "
        "preferred. Cultural fit is our top priority. US citizen only."
    )
    resp = client.post(f"{BASE}/detect-bias", json={"job_description": biased_jd})
    resp.raise_for_status()
    pp(resp.json())

    section("POST /detect-bias  (neutral JD)")
    neutral_jd = (
        "We are seeking a Senior Python Engineer with 5+ years of experience. "
        "Skills: FastAPI, PostgreSQL, Docker, AWS. Equal opportunity employer. "
        "Remote-friendly. Visa sponsorship available."
    )
    resp = client.post(f"{BASE}/detect-bias", json={"job_description": neutral_jd})
    resp.raise_for_status()
    print(f"  bias_score: {resp.json()['bias_score']:.3f}  (expected low)")

    # ── Candidate scoring ─────────────────────────────────────────────────
    section("POST /score-candidate")
    resume_text = (
        "Senior Python engineer, 7 years. FastAPI, PostgreSQL, Docker, AWS certified. "
        "Led ML projects with scikit-learn and pandas. Mentored 4 junior engineers."
    )
    resp = client.post(
        f"{BASE}/score-candidate",
        json={
            "job_description": neutral_jd,
            "resume_text": resume_text,
            "candidate_id": "demo_c01",
            "jd_skills": ["python", "fastapi", "postgresql", "docker", "aws"],
            "resume_skills": ["python", "fastapi", "postgresql", "docker", "aws",
                              "scikit-learn", "pandas", "leadership"],
        },
    )
    resp.raise_for_status()
    pp(resp.json())

    # ── Batch scoring ─────────────────────────────────────────────────────
    section("POST /score-candidates/batch")
    resp = client.post(
        f"{BASE}/score-candidates/batch",
        json={
            "job_description": neutral_jd,
            "candidates": [
                {
                    "candidate_id": "strong",
                    "resume_text": (
                        "8 years Python. FastAPI, AWS, Docker, PostgreSQL expert. "
                        "Designed distributed systems at scale."
                    ),
                    "skills": ["python", "fastapi", "aws", "docker", "postgresql"],
                },
                {
                    "candidate_id": "marginal",
                    "resume_text": "2 years Python. Basic Flask. Learning Docker.",
                    "skills": ["python", "flask"],
                },
                {
                    "candidate_id": "poor",
                    "resume_text": "Marketing specialist. Excel, PowerPoint, CRM tools.",
                    "skills": [],
                },
            ],
        },
    )
    resp.raise_for_status()
    for r in resp.json():
        print(f"  {r['candidate_id']:12s}  score={r['final_score']:.3f}  {r['recommendation']}")

    # ── Fairness metrics ──────────────────────────────────────────────────
    section("POST /fairness-metrics")
    resp = client.post(
        f"{BASE}/fairness-metrics",
        json={
            "scores": [0.82, 0.61, 0.90, 0.38, 0.74, 0.29, 0.85, 0.55],
            "groups": ["A", "B", "A", "B", "A", "B", "A", "B"],
            "threshold": 0.5,
            "y_true": [1, 1, 1, 0, 1, 0, 1, 1],
        },
    )
    resp.raise_for_status()
    data = resp.json()
    print(f"  DPD  : {data['demographic_parity_difference']:.4f}")
    print(f"  DPR  : {data['demographic_parity_ratio']:.4f}")
    print(f"  DI   : {data['disparate_impact_ratio']:.4f}  EEOC={'PASS' if data['disparate_impact_pass'] else 'FAIL'}")
    print(f"  EOD  : {data.get('equal_opportunity_difference', 'N/A')}")
    print("\n  Group stats:")
    for g in data["group_stats"]:
        print(f"    {g['group']}: {g['selected']}/{g['count']} selected  (rate={g['selection_rate']:.2f})")
    print("\n  Recommendations:")
    for rec in data["recommendations"]:
        print(f"    • {rec}")

    print("\n\n✓ All endpoints responded successfully.")


if __name__ == "__main__":
    try:
        main()
    except httpx.ConnectError:
        print(
            "\n[ERROR] Could not connect to API.\n"
            "Make sure the server is running:\n"
            "  uvicorn api.main:app --reload --port 8000\n",
            file=sys.stderr,
        )
        sys.exit(1)