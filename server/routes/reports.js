import { Router } from "express";
import Candidate from "../models/Candidate.js";
import Job from "../models/Job.js";
import { fairnessMetrics } from "../config/mlService.js";

const router = Router();

// GET /api/reports/audit/:jobId  – full audit report for a job
router.get("/audit/:jobId", async (req, res) => {
  const job = await Job.findById(req.params.jobId).lean();
  if (!job) return res.status(404).json({ error: "Job not found" });

  const candidates = await Candidate.find({
    jobId: req.params.jobId,
    status: "scored",
  })
    .sort({ finalScore: -1 })
    .lean();

  // Build fairness metrics if groups are labelled
  let fairness = null;
  const labelled = candidates.filter((c) => c.group && c.finalScore !== null);
  if (labelled.length >= 2) {
    try {
      fairness = await fairnessMetrics(
        labelled.map((c) => c.finalScore),
        labelled.map((c) => c.group)
      );
    } catch (e) {
      console.error("Fairness metrics failed:", e.message);
    }
  }

  // Summary stats
  const scores = candidates.map((c) => c.finalScore).filter(Boolean);
  const avgScore = scores.length ? scores.reduce((a, b) => a + b, 0) / scores.length : null;

  const tiers = { "Strong Match": 0, "Good Match": 0, "Marginal Match": 0, "Poor Match": 0 };
  candidates.forEach((c) => {
    if (c.recommendation && tiers[c.recommendation] !== undefined)
      tiers[c.recommendation]++;
  });

  res.json({
    job,
    summary: {
      total: candidates.length,
      avgScore,
      tiers,
    },
    candidates: candidates.map((c) => ({
      _id: c._id,
      filename: c.filename,
      finalScore: c.finalScore,
      recommendation: c.recommendation,
      skills: c.skills,
      matchedSkills: c.matchedSkills,
      missingSkills: c.missingSkills,
      skillCoverage: c.skillCoverage,
      group: c.group,
    })),
    fairness,
    generatedAt: new Date().toISOString(),
  });
});

// POST /api/reports/fairness  – ad-hoc fairness analysis
router.post("/fairness", async (req, res) => {
  const { scores, groups, threshold, yTrue } = req.body;
  if (!scores?.length || !groups?.length)
    return res.status(400).json({ error: "scores and groups are required" });

  const result = await fairnessMetrics(scores, groups, threshold, yTrue);
  res.json(result);
});

export default router;
