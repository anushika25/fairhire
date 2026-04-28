import axios from "axios";
import FormData from "form-data";

const ML_BASE = process.env.ML_API_URL || "http://localhost:8000";

const ml = axios.create({ baseURL: ML_BASE, timeout: 60_000 });

// Auto-retry on network errors / 5xx (up to 2 retries)
ml.interceptors.response.use(undefined, async (err) => {
  const config = err.config;
  if (!config || config.__retryCount >= 2) return Promise.reject(err);
  if (err.response && err.response.status < 500) return Promise.reject(err);
  config.__retryCount = (config.__retryCount || 0) + 1;
  await new Promise((r) => setTimeout(r, 1000 * config.__retryCount));
  return ml(config);
});

export async function checkHealth() {
  const { data } = await ml.get("/health");
  return data;
}

export async function parseResume(buffer, filename) {
  const form = new FormData();
  form.append("file", buffer, { filename, contentType: "application/pdf" });
  const { data } = await ml.post("/parse-resume", form, {
    headers: form.getHeaders(),
    timeout: 120_000, // PDF parsing can be slow
  });
  return data;
}

export async function detectBias(jobDescription) {
  const { data } = await ml.post("/detect-bias", { job_description: jobDescription });
  return data;
}

export async function scoreCandidate(jobDescription, resumeText, candidateId = null) {
  const { data } = await ml.post("/score-candidate", {
    job_description: jobDescription,
    resume_text: resumeText,
    candidate_id: candidateId,
  });
  return data;
}

export async function scoreBatch(jobDescription, candidates) {
  const { data } = await ml.post("/score-candidates/batch", {
    job_description: jobDescription,
    candidates,
  });
  return data;
}

export async function fairnessMetrics(scores, groups, threshold = 0.5, yTrue = null) {
  const { data } = await ml.post("/fairness-metrics", {
    scores,
    groups,
    threshold,
    ...(yTrue && { y_true: yTrue }),
  });
  return data;
}
