import axios from "axios";

const api = axios.create({ baseURL: "/api" });

// ── Health ──────────────────────────────────────────────────────────────────
export const getHealth = () => api.get("/health").then((r) => r.data);
export const getMlHealth = () => api.get("/ml-health").then((r) => r.data);

// ── Jobs ────────────────────────────────────────────────────────────────────
export const getJobs = () => api.get("/jobs").then((r) => r.data);
export const getJob = (id) => api.get(`/jobs/${id}`).then((r) => r.data);
export const createJob = (data) => api.post("/jobs", data).then((r) => r.data);
export const updateJob = (id, data) => api.patch(`/jobs/${id}`, data).then((r) => r.data);
export const deleteJob = (id) => api.delete(`/jobs/${id}`).then((r) => r.data);
export const reanalyseJob = (id) => api.post(`/jobs/${id}/reanalyse`).then((r) => r.data);

// ── Resumes ─────────────────────────────────────────────────────────────────
export const getCandidates = (jobId) =>
  api.get("/resumes", { params: jobId ? { jobId } : {} }).then((r) => r.data);

export const uploadResume = (file, jobId, group = null) => {
  const fd = new FormData();
  fd.append("resume", file);
  fd.append("jobId", jobId);
  if (group) fd.append("group", group);
  return api.post("/resumes/upload", fd).then((r) => r.data);
};

export const uploadBatch = (files, jobId) => {
  const fd = new FormData();
  files.forEach((f) => fd.append("resumes", f));
  fd.append("jobId", jobId);
  return api.post("/resumes/upload/batch", fd).then((r) => r.data);
};

export const deleteCandidate = (id) => api.delete(`/resumes/${id}`).then((r) => r.data);

// ── Reports ─────────────────────────────────────────────────────────────────
export const getAuditReport = (jobId) =>
  api.get(`/reports/audit/${jobId}`).then((r) => r.data);
