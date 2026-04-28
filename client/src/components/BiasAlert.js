import clsx from "clsx";

const CATEGORY_COLORS = {
  gender: "bg-purple-100 text-purple-700 border-purple-200",
  age: "bg-orange-100 text-orange-700 border-orange-200",
  disability: "bg-blue-100 text-blue-700 border-blue-200",
  race: "bg-red-100 text-red-700 border-red-200",
  default: "bg-slate-100 text-slate-700 border-slate-200",
};

export default function BiasAlert({ biasScore, categories = [], flaggedPhrases = [], summary, mlProbability }) {
  if (biasScore === null || biasScore === undefined) return null;

  const level = biasScore >= 0.7 ? "high" : biasScore >= 0.4 ? "medium" : "low";
  const levelConfig = {
    high: { label: "High Bias Risk", bar: "bg-danger", text: "text-danger", bg: "bg-red-50 border-red-200" },
    medium: { label: "Moderate Bias Risk", bar: "bg-amber", text: "text-amber", bg: "bg-amber-50 border-amber-200" },
    low: { label: "Low Bias Risk", bar: "bg-success", text: "text-success", bg: "bg-green-50 border-green-200" },
  }[level];

  return (
    <div className={clsx("rounded-xl border p-5 space-y-4", levelConfig.bg)}>
      {/* Header */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <WarningIcon className={clsx("w-5 h-5", levelConfig.text)} />
          <span className={clsx("font-body font-semibold text-sm", levelConfig.text)}>{levelConfig.label}</span>
        </div>
        <span className={clsx("font-mono font-medium text-sm", levelConfig.text)}>
          {(biasScore * 100).toFixed(0)}% bias score
        </span>
      </div>

      {/* Progress bar */}
      <div className="h-2 rounded-full bg-black/10 overflow-hidden">
        <div className={clsx("h-full rounded-full transition-all", levelConfig.bar)}
          style={{ width: `${biasScore * 100}%` }} />
      </div>

      {/* Summary */}
      {summary && <p className="text-sm font-body text-ink/70">{summary}</p>}

      {/* Categories */}
      {categories.length > 0 && (
        <div className="flex flex-wrap gap-1.5">
          {categories.map((cat) => (
            <span key={cat}
              className={clsx("badge border capitalize", CATEGORY_COLORS[cat] || CATEGORY_COLORS.default)}>
              {cat}
            </span>
          ))}
        </div>
      )}

      {/* Flagged phrases */}
      {flaggedPhrases.length > 0 && (
        <div className="space-y-2">
          <p className="text-xs font-body font-semibold text-ink/50 uppercase tracking-wide">Flagged phrases</p>
          <div className="space-y-1.5">
            {flaggedPhrases.map((p, i) => (
              <div key={i} className="flex items-start gap-3 text-sm font-body bg-white/60 rounded-lg px-3 py-2">
                <span className="font-medium text-ink line-through decoration-danger/60">"{p.phrase}"</span>
                {p.suggestion && (
                  <>
                    <span className="text-ink/40 shrink-0">→</span>
                    <span className="text-success font-medium">"{p.suggestion}"</span>
                  </>
                )}
                <span className={clsx("badge ml-auto shrink-0 border capitalize",
                  CATEGORY_COLORS[p.category] || CATEGORY_COLORS.default)}>
                  {p.category}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* ML confidence */}
      {mlProbability !== null && mlProbability !== undefined && (
        <p className="text-xs text-ink/40 font-body">
          ML confidence: {(mlProbability * 100).toFixed(1)}%
        </p>
      )}
    </div>
  );
}

function WarningIcon({ className }) {
  return (
    <svg className={className} fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
      <path strokeLinecap="round" strokeLinejoin="round" d="M12 9v4m0 4h.01M10.29 3.86L1.82 18a2 2 0 001.71 3h16.94a2 2 0 001.71-3L13.71 3.86a2 2 0 00-3.42 0z" />
    </svg>
  );
}
