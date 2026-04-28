import { Router } from "express";
import multer from "multer";
import Candidate from "../models/Candidate.js";
import Job from "../models/Job.js";
import { parseResume, scoreCandidate } from "../config/mlService.js";

const router = Router();
const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 10 * 1024 * 1024 },
  fileFilter: (_req, file, cb) => {
    if (!file.originalname.toLowerCase().endsWith(".pdf"))
      return cb(new Error("Only PDF files accepted"));
    cb(null, true);
  },
});

// GET /api/resumes?jobId=
router.get("/", async (req, res) => {
  const filter = req.query.jobId ? { jobId: req.query.jobId } : {};
  const candidates = await Candidate.find(filter).sort({ finalScore: -1 }).lean();
  res.json(candidates);
});

// GET /api/resumes/:id
router.get("/:id", async (req, res) => {
  const c = await Candidate.findById(req.params.id).lean();
  if (!c) return res.status(404).json({ error: "Candidate not found" });
  res.json(c);
});

// Helper: parse + score a single candidate record
async function processCandidate(candidateId, fileBuffer, filename, job) {
  try {
    // Step 1: Parse
    const parsed = await parseResume(fileBuffer, filename);
    console.log(`[parse] ${filename} → skills=${parsed.skills?.length}, text=${parsed.anonymized_text?.length} chars`);

    await Candidate.findByIdAndUpdate(candidateId, {
      anonymisedText: parsed.anonymized_text || "",
      skills: parsed.skills || [],
      experienceYears: parsed.experience_years || 0,
      jobTitles: parsed.job_titles || [],
      education: parsed.education || [],
      status: "parsed",
    });

    // Step 2: Score
    const resumeText = parsed.anonymized_text || "";
    if (!resumeText || resumeText.length < 20) {
      console.warn(`[score] ${filename} — resume text too short, skipping scoring`);
      await Candidate.findByIdAndUpdate(candidateId, {
        status: "error",
        errorMessage: "Resume text too short or empty after parsing",
      });
      return;
    }

    const score = await scoreCandidate(job.description, resumeText, candidateId.toString());
    console.log(`[score] ${filename} → final_score=${score.final_score}, rec=${score.recommendation}`);

    await Candidate.findByIdAndUpdate(candidateId, {
      tfidfScore: score.tfidf_score,
      sbertScore: score.sbert_score,
      finalScore: score.final_score,
      matchedSkills: score.matched_skills || [],
      missingSkills: score.missing_skills || [],
      skillCoverage: score.skill_coverage,
      recommendation: score.recommendation,
      status: "scored",
    });
  } catch (err) {
    console.error(`[process] ${filename} failed:`, err.message);
    await Candidate.findByIdAndUpdate(candidateId, {
      status: "error",
      errorMessage: err.message,
    });
  }
}

// POST /api/resumes/upload — single PDF
router.post("/upload", upload.single("resume"), async (req, res) => {
  if (!req.file) return res.status(400).json({ error: "No file uploaded" });
  const { jobId, group } = req.body;
  if (!jobId) return res.status(400).json({ error: "jobId is required" });

  const job = await Job.findById(jobId);
  if (!job) return res.status(404).json({ error: "Job not found" });

  const candidate = await Candidate.create({
    jobId,
    filename: req.file.originalname,
    group: group || null,
    status: "pending",
  });

  // Process async — don't await
  processCandidate(candidate._id, req.file.buffer, req.file.originalname, job);

  res.status(201).json(candidate);
});

// POST /api/resumes/upload/batch — multiple PDFs
router.post("/upload/batch", upload.array("resumes", 50), async (req, res) => {
  if (!req.files?.length) return res.status(400).json({ error: "No files uploaded" });
  const { jobId } = req.body;
  if (!jobId) return res.status(400).json({ error: "jobId is required" });

  const job = await Job.findById(jobId);
  if (!job) return res.status(404).json({ error: "Job not found" });

  const records = await Candidate.insertMany(
    req.files.map((f) => ({ jobId, filename: f.originalname, status: "pending" }))
  );

  // Process all async
  records.forEach((record, i) => {
    processCandidate(record._id, req.files[i].buffer, req.files[i].originalname, job);
  });

  res.status(201).json({ queued: records.length, ids: records.map((r) => r._id) });
});

// DELETE /api/resumes/:id
router.delete("/:id", async (req, res) => {
  await Candidate.findByIdAndDelete(req.params.id);
  res.json({ success: true });
});

export default router;
