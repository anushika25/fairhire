import { useEffect, useState } from "react";
import Link from "next/link";
import Layout from "../components/Layout";
import { getJobs, getCandidates, deleteJob } from "../services/api";
import clsx from "clsx";

const BIAS_COLOR = (s) =>
  s >= 0.7 ? "text-danger" : s >= 0.4 ? "text-amber" : "text-success";
const BIAS_LABEL = (s) =>
  s >= 0.7 ? "High" : s >= 0.4 ? "Medium" : "Low";

export default function Dashboard() {
  const [jobs, setJobs] = useState([]);
  const [stats, setStats] = useState({ total: 0, scored: 0, avgScore: null });
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    Promise.all([getJobs(), getCandidates()])
      .then(([j, c]) => {
        setJobs(j);
        const scored = c.filter((x) => x.finalScore != null);
        const avg = scored.length
          ? scored.reduce((a, b) => a + b.finalScore, 0) / scored.length
          : null;
        setStats({ total: c.length, scored: scored.length, avgScore: avg });
      })
      .finally(() => setLoading(false));
  }, []);

  const handleDelete = async (id) => {
    if (!confirm("Delete this job?")) return;
    await deleteJob(id);
    setJobs((j) => j.filter((x) => x._id !== id));
  };

  return (
    <Layout title="Dashboard">
      {/* Stat cards */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-8">
        {[
          { label: "Total Jobs", value: jobs.length },
          { label: "Candidates", value: stats.total },
          { label: "Scored", value: stats.scored },
          { label: "Avg Score", value: stats.avgScore != null ? `${Math.round(stats.avgScore * 100)}%` : "—" },
        ].map(({ label, value }) => (
          <div key={label} className="card p-5">
            <p className="text-xs font-body font-semibold text-ink/40 uppercase tracking-wide mb-1">{label}</p>
            <p className="font-display text-3xl text-ink">{loading ? "…" : value}</p>
          </div>
        ))}
      </div>

      {/* Jobs table */}
      <div className="card overflow-hidden">
        <div className="flex items-center justify-between px-6 py-4 border-b border-surface-3">
          <h2 className="font-display text-xl text-ink">Job Listings</h2>
          <Link href="/jobs/new" className="btn-primary text-sm">+ New Job</Link>
        </div>

        {loading ? (
          <div className="p-12 text-center text-slate-light font-body text-sm">Loading…</div>
        ) : jobs.length === 0 ? (
          <div className="p-12 text-center">
            <p className="font-body text-slate-light text-sm mb-3">No jobs yet.</p>
            <Link href="/jobs/new" className="btn-primary text-sm">Create your first job</Link>
          </div>
        ) : (
          <table className="w-full text-sm font-body">
            <thead>
              <tr className="border-b border-surface-3 text-ink/40 text-xs uppercase tracking-wide">
                {["Title", "Status", "Bias Score", "Created", "Actions"].map((h) => (
                  <th key={h} className="text-left px-6 py-3 font-semibold">{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {jobs.map((job) => (
                <tr key={job._id} className="border-b border-surface-3 last:border-0 hover:bg-surface-2 transition-colors">
                  <td className="px-6 py-3.5">
                    <Link href={`/jobs/${job._id}`} className="font-medium text-ink hover:text-sage transition-colors">
                      {job.title}
                    </Link>
                    <p className="text-xs text-slate-light">{job.company}</p>
                  </td>
                  <td className="px-6 py-3.5">
                    <span className={clsx("badge capitalize",
                      job.status === "active" ? "bg-green-100 text-green-700" :
                      job.status === "analysing" ? "bg-blue-100 text-blue-600" : "bg-slate-100 text-slate-600")}>
                      {job.status}
                    </span>
                  </td>
                  <td className="px-6 py-3.5">
                    {job.biasScore != null ? (
                      <span className={clsx("font-semibold", BIAS_COLOR(job.biasScore))}>
                        {BIAS_LABEL(job.biasScore)} ({(job.biasScore * 100).toFixed(0)}%)
                      </span>
                    ) : <span className="text-slate-light">—</span>}
                  </td>
                  <td className="px-6 py-3.5 text-slate-light text-xs">
                    {new Date(job.createdAt).toLocaleDateString()}
                  </td>
                  <td className="px-6 py-3.5">
                    <div className="flex items-center gap-3">
                      <Link href={`/upload?jobId=${job._id}`} className="text-sage hover:underline text-xs">Upload</Link>
                      <Link href={`/audit?jobId=${job._id}`} className="text-sage hover:underline text-xs">Audit</Link>
                      <button onClick={() => handleDelete(job._id)} className="text-danger/60 hover:text-danger text-xs">Delete</button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </Layout>
  );
}
