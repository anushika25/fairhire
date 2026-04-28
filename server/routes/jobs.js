import { Router } from "express";
import Job from "../models/Job.js";
import { detectBias } from "../config/mlService.js";

const router = Router();

// GET /api/jobs  – list all jobs
router.get("/", async (_req, res) => {
  const jobs = await Job.find().sort({ createdAt: -1 }).lean();
  res.json(jobs);
});

// GET /api/jobs/:id
router.get("/:id", async (req, res) => {
  const job = await Job.findById(req.params.id).lean();
  if (!job) return res.status(404).json({ error: "Job not found" });
  res.json(job);
});

// POST /api/jobs  – create and immediately analyse for bias
router.post("/", async (req, res) => {
  const { title, description, company } = req.body;
  if (!title || !description)
    return res.status(400).json({ error: "title and description are required" });

  const job = await Job.create({ title, description, company, status: "analysing" });

  // Fire-and-forget bias analysis (non-blocking)
  detectBias(description)
    .then((report) => {
      return Job.findByIdAndUpdate(job._id, {
        biasScore: report.bias_score,
        mlProbability: report.ml_probability,
        ruleHitCount: report.rule_hit_count,
        biasCategories: report.categories,
        flaggedPhrases: report.flagged_phrases.map((p) => ({
          phrase: p.phrase,
          category: p.category,
          suggestion: p.suggestion,
        })),
        biasSummary: report.summary,
        biasAnalysedAt: new Date(),
        status: "active",
      });
    })
    .catch((err) => {
      console.error("Bias analysis failed:", err.message);
      Job.findByIdAndUpdate(job._id, { status: "active" }).catch(() => {});
    });

  res.status(201).json(job);
});

// PATCH /api/jobs/:id  – update job fields
router.patch("/:id", async (req, res) => {
  const job = await Job.findByIdAndUpdate(req.params.id, req.body, { new: true });
  if (!job) return res.status(404).json({ error: "Job not found" });
  res.json(job);
});

// DELETE /api/jobs/:id
router.delete("/:id", async (req, res) => {
  await Job.findByIdAndDelete(req.params.id);
  res.json({ success: true });
});

// POST /api/jobs/:id/reanalyse  – re-run bias detection
router.post("/:id/reanalyse", async (req, res) => {
  const job = await Job.findById(req.params.id);
  if (!job) return res.status(404).json({ error: "Job not found" });

  const report = await detectBias(job.description);

  const updated = await Job.findByIdAndUpdate(
    job._id,
    {
      biasScore: report.bias_score,
      mlProbability: report.ml_probability,
      ruleHitCount: report.rule_hit_count,
      biasCategories: report.categories,
      flaggedPhrases: report.flagged_phrases.map((p) => ({
        phrase: p.phrase,
        category: p.category,
        suggestion: p.suggestion,
      })),
      biasSummary: report.summary,
      biasAnalysedAt: new Date(),
      status: "active",
    },
    { new: true }
  );

  res.json(updated);
});

export default router;
