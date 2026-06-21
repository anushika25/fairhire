# FairHire

AI-powered recruitment platform designed to promote fair and unbiased hiring practices. The system analyzes candidate profiles based on skills and qualifications while minimizing the impact of unconscious bias in the screening process.

```
fairhire/
├── ml/        FastAPI + scikit-learn + Sentence-BERT  (port 8000)
├── server/    Node.js + Express + MongoDB             (port 3001)
├── client/    Next.js 14 + Tailwind CSS               (port 3000)
└── docker-compose.yml
```

## Quick Start (Docker)

```bash
cp .env.example .env
docker-compose up --build
```

| Service | URL |
|---------|-----|
| Frontend | http://localhost:3000 |
| Node API | http://localhost:3001/api |
| ML API Swagger | http://localhost:8000/docs |

> First run takes a few minutes — ML container downloads Python deps + spaCy model.

---

## Manual Setup

**ML API (Python 3.11+)**
```bash
cd ml && pip install -r requirements.txt
python -m spacy download en_core_web_sm
uvicorn api.main:app --reload --port 8000
```

**Node Server**
```bash
cd server && cp .env.example .env && npm install && npm run dev
```

**Next.js Client**
```bash
cd client && npm install && npm run dev
```

---

## Architecture

```
Browser → Next.js (3000)
              ↓ /api proxy
           Express (3001)
              ├── MongoDB (27017)   jobs · candidates · scores
              └── FastAPI (8000)    ML inference
                      ├── POST /parse-resume
                      ├── POST /detect-bias
                      ├── POST /score-candidate
                      ├── POST /score-candidates/batch
                      └── POST /fairness-metrics
```

## Node API Reference

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/health` | Server health |
| GET | `/api/ml-health` | ML service health (proxied) |
| GET/POST | `/api/jobs` | List / create jobs |
| GET/PATCH/DELETE | `/api/jobs/:id` | Job CRUD |
| POST | `/api/jobs/:id/reanalyse` | Re-run bias detection |
| GET | `/api/resumes?jobId=` | List candidates |
| POST | `/api/resumes/upload` | Single PDF upload → parse → score |
| POST | `/api/resumes/upload/batch` | Batch PDF upload |
| DELETE | `/api/resumes/:id` | Remove candidate |
| GET | `/api/reports/audit/:jobId` | Full audit report with fairness |
| POST | `/api/reports/fairness` | Ad-hoc fairness metrics |

## Features

- **Bias Detection** — Rule lexicon + ML classifier flags gendered/ageist/racial language with replacement suggestions
- **Resume Anonymisation** — PII stripped before scoring; name/email/phone never stored
- **Blind Scoring** — TF-IDF cosine + Sentence-BERT semantic similarity
- **Fairness Metrics** — Demographic parity, disparate impact (EEOC 4/5ths), equal opportunity
- **ML Status Indicator** — Live sidebar indicator shows ML API health
- **Audit Reports** — Bias report + score distribution + tier breakdown + fairness radar + ranked candidates
