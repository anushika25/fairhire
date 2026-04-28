import { useEffect, useState } from "react";
import { useRouter } from "next/router";
import Link from "next/link";
import Layout from "../components/Layout";
import BiasAlert from "../components/BiasAlert";
import { ScoreDistributionChart, TierBreakdownChart, FairnessRadar } from "../components/ScoreChart";
import { getJobs, getAuditReport } from "../services/api";
import clsx from "clsx";

export default function Audit() {
  const router = useRouter();
  const { jobId } = router.query;

  const [jobs, setJobs] = useState([]);
  const [selectedJob, setSelectedJob] = useState(jobId || "");
  const [report, setReport] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => { getJobs().then(setJobs); }, []);
  useEffect(() => { if (jobId) setSelectedJob(jobId); }, [jobId]);

  useEffect(() => {
    if (!selectedJob) return;
    setLoading(true);
    setError(null);
    getAuditReport(selectedJob)
      .then(setReport)
      .catch((e) => setError(e.response?.data?.error || "Failed to load report."))
      .finally(() => setLoading(false));
  }, [selectedJob]);

  const scored = report?.candidates?.filter((c) => c.finalScore != null) || [];

  return (
    <Layout title="Audit Report">
      {/* Job selector */}
      <div className="flex items-center gap-4 mb-6">
        <select className="input max-w-xs" value={selectedJob} onChange={(e) => setSelectedJob(e.target.value)}>
          <option value="">— Select a job —</option>
          {jobs.map((j) => <option key={j._id} value={j._id}>{j.title}</option>)}
        </select>
        {report && (
          <span className="text-xs text-slate-light font-body">
            Generated {new Date(report.generatedAt).toLocaleString()}
          </span>
        )}
      </div>

      {loading && <Spinner />}
      {error && <p className="text-sm text-danger font-body bg-red-50 rounded-lg px-4 py-3">{error}</p>}

      {report && !loading && (
        <div className="space-y-6">
          {/* Summary strip */}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            {[
              { label: "Total Candidates", value: report.summary.total },
              { label: "Scored", value: scored.length },
              { label: "Avg Score", value: report.summary.avgScore != null ? `${Math.round(report.summary.avgScore * 100)}%` : "—" },
              { label: "Strong Matches", value: report.summary.tiers["Strong Match"] || 0 },
            ].map(({ label, value }) => (
              <div key={label} className="card p-5">
                <p className="text-xs font-body font-semibold text-ink/40 uppercase tracking-wide mb-1">{label}</p>
                <p className="font-display text-3xl text-ink">{value}</p>
              </div>
            ))}
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            {/* Left: Bias + Charts */}
            <div className="lg:col-span-1 space-y-5">
              {/* Bias report */}
              {report.job.biasScore != null && (
                <div className="card p-5">
                  <h3 className="font-display text-lg mb-3">JD Bias Analysis</h3>
                  <BiasAlert biasScore={report.job.biasScore} categories={report.job.biasCategories}
                    flaggedPhrases={report.job.flaggedPhrases} summary={report.job.biasSummary}
                    mlProbability={report.job.mlProbability} />
                </div>
              )}

              {/* Tier breakdown */}
              <div className="card p-5">
                <h3 className="font-display text-lg mb-3">Tier Breakdown</h3>
                <TierBreakdownChart tiers={report.summary.tiers} />
              </div>

              {/* Score distribution */}
              {scored.length > 0 && (
                <div className="card p-5">
                  <h3 className="font-display text-lg mb-3">Score Distribution</h3>
                  <ScoreDistributionChart candidates={scored} />
                </div>
              )}

              {/* Fairness metrics */}
              {report.fairness && (
                <div className="card p-5 space-y-4">
                  <h3 className="font-display text-lg">Fairness Metrics</h3>
                  <FairnessMetricsPanel fairness={report.fairness} />
                  {report.fairness.group_stats && (
                    <FairnessRadar groupStats={report.fairness.group_stats} />
                  )}
                </div>
              )}
            </div>

            {/* Right: Candidate ranking */}
            <div className="lg:col-span-2">
              <div className="card overflow-hidden">
                <div className="px-6 py-4 border-b border-surface-3">
                  <h3 className="font-display text-xl">Candidate Ranking</h3>
                </div>
                <table className="w-full text-sm font-body">
                  <thead>
                    <tr className="border-b border-surface-3 text-ink/40 text-xs uppercase tracking-wide">
                      {["#", "File", "Score", "Recommendation", "Skill Coverage", ""].map((h) => (
                        <th key={h} className="text-left px-4 py-3 font-semibold">{h}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {report.candidates.map((c, i) => (
                      <tr key={c._id} className="border-b border-surface-3 last:border-0 hover:bg-surface-2 transition-colors">
                        <td className="px-4 py-3 text-ink/40 font-mono text-xs">{i + 1}</td>
                        <td className="px-4 py-3 max-w-[160px]">
                          <p className="font-medium text-ink truncate text-xs">{c.filename}</p>
                        </td>
                        <td className="px-4 py-3">
                          {c.finalScore != null ? (
                            <ScorePill score={c.finalScore} />
                          ) : <span className="text-slate-light text-xs">—</span>}
                        </td>
                        <td className="px-4 py-3">
                          {c.recommendation ? (
                            <RecommendationBadge rec={c.recommendation} />
                          ) : <span className="text-slate-light text-xs">—</span>}
                        </td>
                        <td className="px-4 py-3">
                          {c.skillCoverage != null ? (
                            <div className="flex items-center gap-2">
                              <div className="w-16 h-1.5 rounded-full bg-surface-3 overflow-hidden">
                                <div className="h-full rounded-full bg-sage"
                                  style={{ width: `${c.skillCoverage * 100}%` }} />
                              </div>
                              <span className="text-xs text-slate-light font-mono">
                                {Math.round(c.skillCoverage * 100)}%
                              </span>
                            </div>
                          ) : "—"}
                        </td>
                        <td className="px-4 py-3">
                          {c.skills?.length > 0 && (
                            <div className="flex flex-wrap gap-0.5 max-w-[120px]">
                              {c.skills.slice(0, 3).map((s) => (
                                <span key={s} className="badge bg-surface-3 text-slate text-[10px]">{s}</span>
                              ))}
                            </div>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                {report.candidates.length === 0 && (
                  <div className="p-10 text-center text-slate-light font-body text-sm">
                    No scored candidates yet.
                    <Link href={`/upload?jobId=${selectedJob}`} className="text-sage underline ml-1">Upload →</Link>
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>
      )}

      {!selectedJob && !loading && (
        <div className="card p-16 text-center text-slate-light font-body text-sm">
          Select a job above to generate its audit report.
        </div>
      )}
    </Layout>
  );
}

// ── Sub-components ────────────────────────────────────────────────────────────
function ScorePill({ score }) {
  const pct = Math.round(score * 100);
  const color = pct >= 70 ? "text-success bg-green-50" : pct >= 50 ? "text-amber bg-amber-50" : "text-danger bg-red-50";
  return <span className={clsx("font-mono font-semibold text-xs px-2 py-1 rounded-md", color)}>{pct}%</span>;
}

function RecommendationBadge({ rec }) {
  const styles = {
    "Strong Match": "bg-green-100 text-green-700",
    "Good Match": "bg-sage/10 text-sage-dark",
    "Marginal Match": "bg-amber-100 text-amber-700",
    "Poor Match": "bg-red-100 text-red-600",
  };
  return <span className={clsx("badge text-[10px]", styles[rec] || "bg-slate-100 text-slate-600")}>{rec}</span>;
}

function FairnessMetricsPanel({ fairness }) {
  const metrics = [
    { label: "Demographic Parity Diff", value: fairness.demographic_parity_difference, ideal: "0", warn: (v) => Math.abs(v) > 0.1 },
    { label: "Demographic Parity Ratio", value: fairness.demographic_parity_ratio, ideal: "1.0", warn: (v) => v < 0.8 },
    { label: "Disparate Impact Ratio", value: fairness.disparate_impact_ratio, ideal: "≥ 0.8 (EEOC)", warn: (v) => v < 0.8 },
    { label: "Equal Opportunity Diff", value: fairness.equal_opportunity_difference, ideal: "0", warn: (v) => v != null && Math.abs(v) > 0.1 },
  ].filter((m) => m.value != null);

  return (
    <div className="space-y-2">
      {metrics.map(({ label, value, ideal, warn }) => (
        <div key={label} className="flex items-center justify-between text-xs font-body">
          <span className="text-ink/60">{label}</span>
          <div className="text-right">
            <span className={clsx("font-mono font-semibold", warn(value) ? "text-danger" : "text-success")}>
              {typeof value === "number" ? value.toFixed(3) : value}
            </span>
            <span className="text-ink/30 ml-1">(ideal: {ideal})</span>
          </div>
        </div>
      ))}
      {fairness.recommendations?.length > 0 && (
        <div className="mt-3 space-y-1">
          {fairness.recommendations.map((r, i) => (
            <p key={i} className="text-xs text-ink/60 font-body bg-surface-2 rounded px-2 py-1">• {r}</p>
          ))}
        </div>
      )}
    </div>
  );
}

function Spinner() {
  return (
    <div className="flex justify-center py-16">
      <div className="w-6 h-6 border-2 border-sage/30 border-t-sage rounded-full animate-spin" />
    </div>
  );
}
