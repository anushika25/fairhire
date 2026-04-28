import clsx from "clsx";

const REC_STYLES = {
  "Strong Match": "bg-green-100 text-green-700 border-green-200",
  "Good Match": "bg-sage/10 text-sage-dark border-sage/20",
  "Marginal Match": "bg-amber-100 text-amber-700 border-amber-200",
  "Poor Match": "bg-red-100 text-red-700 border-red-200",
};

const STATUS_STYLES = {
  pending: "bg-slate-100 text-slate-600",
  parsed: "bg-blue-100 text-blue-600",
  scored: "bg-green-100 text-green-700",
  error: "bg-red-100 text-red-600",
};

export default function CandidateCard({ candidate, onDelete }) {
  const { filename, finalScore, recommendation, skills = [], matchedSkills = [],
    missingSkills = [], skillCoverage, status, experienceYears } = candidate;

  const scorePercent = finalScore != null ? Math.round(finalScore * 100) : null;
  const arc = scorePercent != null ? `${scorePercent}, 100` : null;
  const strokeColor = scorePercent >= 70 ? "#4A7C59" : scorePercent >= 50 ? "#C8873A" : "#C0392B";

  return (
    <div className="card p-5 space-y-4">
      {/* Header */}
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <p className="font-body font-semibold text-ink truncate text-sm">{filename}</p>
          {experienceYears > 0 && (
            <p className="text-xs text-slate-light font-body mt-0.5">{experienceYears} yrs experience</p>
          )}
        </div>
        <span className={clsx("badge shrink-0 capitalize", STATUS_STYLES[status] || STATUS_STYLES.pending)}>
          {status}
        </span>
      </div>

      {/* Score ring */}
      {scorePercent !== null && (
        <div className="flex items-center gap-4">
          <svg viewBox="0 0 36 36" className="w-16 h-16 -rotate-90 shrink-0">
            <circle cx="18" cy="18" r="15.9" fill="none" stroke="#EDE9E0" strokeWidth="3" />
            <circle cx="18" cy="18" r="15.9" fill="none" stroke={strokeColor} strokeWidth="3"
              strokeDasharray={arc} strokeLinecap="round"
              style={{ transition: "stroke-dasharray 0.6s ease" }} />
            <text x="18" y="20.5" textAnchor="middle" fontSize="8" fontWeight="600"
              fill="#0D0D0D" style={{ transform: "rotate(90deg)", transformOrigin: "18px 18px" }}>
              {scorePercent}%
            </text>
          </svg>
          <div>
            {recommendation && (
              <span className={clsx("badge border text-xs mb-1", REC_STYLES[recommendation] || "bg-slate-100 text-slate-600")}>
                {recommendation}
              </span>
            )}
            {skillCoverage != null && (
              <p className="text-xs text-slate-light font-body">
                {Math.round(skillCoverage * 100)}% skill coverage
              </p>
            )}
          </div>
        </div>
      )}

      {/* Skills */}
      {matchedSkills.length > 0 && (
        <div>
          <p className="text-xs font-semibold font-body text-ink/40 uppercase tracking-wide mb-1.5">Matched</p>
          <div className="flex flex-wrap gap-1">
            {matchedSkills.slice(0, 6).map((s) => (
              <span key={s} className="badge bg-sage/10 text-sage-dark">{s}</span>
            ))}
          </div>
        </div>
      )}
      {missingSkills.length > 0 && (
        <div>
          <p className="text-xs font-semibold font-body text-ink/40 uppercase tracking-wide mb-1.5">Missing</p>
          <div className="flex flex-wrap gap-1">
            {missingSkills.slice(0, 4).map((s) => (
              <span key={s} className="badge bg-red-50 text-red-500">{s}</span>
            ))}
          </div>
        </div>
      )}

      {/* Footer */}
      {onDelete && (
        <button onClick={() => onDelete(candidate._id)}
          className="text-xs text-slate-light hover:text-danger transition-colors font-body mt-1">
          Remove
        </button>
      )}
    </div>
  );
}
