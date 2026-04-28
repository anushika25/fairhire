import { useEffect, useState } from "react";
import { useRouter } from "next/router";
import Link from "next/link";
import Layout from "../../components/Layout";
import BiasAlert from "../../components/BiasAlert";
import { getJobs, getJob, createJob, reanalyseJob, getCandidates } from "../../services/api";
import CandidateCard from "../../components/CandidateCard";

// ── /jobs  (list) ────────────────────────────────────────────────────────────
export function JobsPage() {
  const [jobs, setJobs] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    getJobs().then(setJobs).finally(() => setLoading(false));
  }, []);

  return (
    <Layout title="Jobs">
      <div className="flex justify-end mb-4">
        <Link href="/jobs/new" className="btn-primary">+ New Job</Link>
      </div>
      {loading ? <Spinner /> : (
        <div className="space-y-3">
          {jobs.map((job) => (
            <Link key={job._id} href={`/jobs/${job._id}`}
              className="card card-hover p-5 flex items-center justify-between gap-4 block">
              <div>
                <p className="font-body font-semibold text-ink">{job.title}</p>
                <p className="text-xs text-slate-light font-body mt-0.5">{job.company} · {new Date(job.createdAt).toLocaleDateString()}</p>
              </div>
              {job.biasScore != null && (
                <div className="text-right shrink-0">
                  <p className="text-xs text-slate-light font-body">Bias Score</p>
                  <p className={`font-mono font-semibold text-sm ${job.biasScore >= 0.7 ? "text-danger" : job.biasScore >= 0.4 ? "text-amber" : "text-success"}`}>
                    {(job.biasScore * 100).toFixed(0)}%
                  </p>
                </div>
              )}
            </Link>
          ))}
          {jobs.length === 0 && (
            <div className="card p-12 text-center text-slate-light font-body text-sm">
              No jobs yet. <Link href="/jobs/new" className="text-sage underline">Create one →</Link>
            </div>
          )}
        </div>
      )}
    </Layout>
  );
}

// ── /jobs/new ─────────────────────────────────────────────────────────────────
export function NewJobPage() {
  const router = useRouter();
  const [form, setForm] = useState({ title: "", company: "", description: "" });
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState(null);

  const submit = async () => {
    if (!form.title || !form.description) return setError("Title and description are required.");
    setSaving(true);
    setError(null);
    try {
      const job = await createJob(form);
      router.push(`/jobs/${job._id}`);
    } catch (e) {
      setError(e.response?.data?.error || "Failed to create job.");
      setSaving(false);
    }
  };

  return (
    <Layout title="New Job">
      <div className="max-w-2xl space-y-5">
        {error && <p className="text-sm text-danger font-body bg-red-50 rounded-lg px-4 py-3">{error}</p>}
        <div>
          <label className="block text-sm font-semibold font-body text-ink mb-1.5">Job Title *</label>
          <input className="input" placeholder="e.g. Senior Software Engineer"
            value={form.title} onChange={(e) => setForm({ ...form, title: e.target.value })} />
        </div>
        <div>
          <label className="block text-sm font-semibold font-body text-ink mb-1.5">Company</label>
          <input className="input" placeholder="Your Company" value={form.company}
            onChange={(e) => setForm({ ...form, company: e.target.value })} />
        </div>
        <div>
          <label className="block text-sm font-semibold font-body text-ink mb-1.5">Job Description *</label>
          <textarea className="input min-h-[200px] resize-y" placeholder="Paste your full job description here…"
            value={form.description} onChange={(e) => setForm({ ...form, description: e.target.value })} />
          <p className="text-xs text-slate-light font-body mt-1">
            Bias analysis runs automatically after saving.
          </p>
        </div>
        <div className="flex gap-3">
          <button onClick={submit} disabled={saving} className="btn-primary">
            {saving ? "Saving…" : "Create & Analyse"}
          </button>
          <Link href="/jobs" className="btn-secondary">Cancel</Link>
        </div>
      </div>
    </Layout>
  );
}

// ── /jobs/[id]  (detail) ──────────────────────────────────────────────────────
export function JobDetailPage({ id }) {
  const [job, setJob] = useState(null);
  const [candidates, setCandidates] = useState([]);
  const [loading, setLoading] = useState(true);
  const [reanalysing, setReanalysing] = useState(false);

  useEffect(() => {
    Promise.all([getJob(id), getCandidates(id)])
      .then(([j, c]) => { setJob(j); setCandidates(c); })
      .finally(() => setLoading(false));
  }, [id]);

  const handleReanalyse = async () => {
    setReanalysing(true);
    const updated = await reanalyseJob(id);
    setJob(updated);
    setReanalysing(false);
  };

  if (loading) return <Layout><Spinner /></Layout>;
  if (!job) return <Layout><p className="text-slate-light font-body">Job not found.</p></Layout>;

  return (
    <Layout>
      <div className="mb-6 flex items-start justify-between gap-4">
        <div>
          <h1 className="font-display text-3xl text-ink">{job.title}</h1>
          <p className="text-sm text-slate-light font-body mt-1">{job.company}</p>
        </div>
        <div className="flex gap-2 shrink-0">
          <button onClick={handleReanalyse} disabled={reanalysing} className="btn-secondary text-sm">
            {reanalysing ? "Analysing…" : "Re-analyse"}
          </button>
          <Link href={`/upload?jobId=${job._id}`} className="btn-primary text-sm">Upload Resumes</Link>
          <Link href={`/audit?jobId=${job._id}`} className="btn-secondary text-sm">View Audit</Link>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 space-y-5">
          {/* Bias alert */}
          {job.biasScore != null && (
            <BiasAlert biasScore={job.biasScore} categories={job.biasCategories}
              flaggedPhrases={job.flaggedPhrases} summary={job.biasSummary}
              mlProbability={job.mlProbability} />
          )}
          {job.biasScore == null && (
            <div className="card p-5 text-center text-slate-light font-body text-sm">
              Bias analysis pending…
            </div>
          )}

          {/* JD text */}
          <div className="card p-5">
            <h3 className="font-display text-lg mb-3">Job Description</h3>
            <p className="text-sm font-body text-ink/70 whitespace-pre-wrap leading-relaxed">{job.description}</p>
          </div>
        </div>

        {/* Candidates sidebar */}
        <div className="space-y-3">
          <h3 className="font-display text-xl">Candidates ({candidates.length})</h3>
          {candidates.length === 0 ? (
            <div className="card p-5 text-center text-slate-light font-body text-sm">
              No resumes yet.<br />
              <Link href={`/upload?jobId=${job._id}`} className="text-sage underline mt-1 inline-block">Upload →</Link>
            </div>
          ) : (
            candidates.map((c) => <CandidateCard key={c._id} candidate={c} />)
          )}
        </div>
      </div>
    </Layout>
  );
}

// ── Route dispatcher ──────────────────────────────────────────────────────────
export default function JobsRouter() {
  const router = useRouter();
  const { slug } = router.query;

  if (!router.isReady) return null;
  if (!slug) return <JobsPage />;
  if (slug[0] === "new") return <NewJobPage />;
  return <JobDetailPage id={slug[0]} />;
}

function Spinner() {
  return (
    <div className="flex justify-center py-16">
      <div className="w-6 h-6 border-2 border-sage/30 border-t-sage rounded-full animate-spin" />
    </div>
  );
}
